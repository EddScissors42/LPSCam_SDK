r"""
PSCamera10.dll (LPSCam C API v3) through ctypes, never against the real camera or the installed services.

- A scripted in-process fake LPSCamService (control pipe + Local\ LPV1 / LPB1 sections + frame tick events on a
  unique LPSCAM_IPC_NAMESPACE) gives exact control over seq, visibilities and timing:
  TrackingState thresholds (0.30 / 0.10), body ids, untracked / extra slots, hand state values, all-or-nothing
  reads (odd seq, torn copies under a writer that keeps rewriting), event-based wake-up latency, the polling
  fallback without tick events, and LPSCam_Close waking a blocked read.
- Joint orientations against the Python reference (LegacyPSCam_Sensor durango_body25.py) on several poses, their
  hand filter state (per handle and slot, frame timestamps, resets) and the assumed floor plane.
- The confidence hold of the real C++ engine (skalitz_parity_cli --feed-confidence-hold) fed through the fake
  service: a held joint stays Tracked through a 200 ms dip that would read Inferred raw.
- The real LPSCamService.exe in synthetic mode: LPSCam_ReadKinectBodies matches a Python port of the 33 -> 25
  mapping on the same published frame (joint order / count / axes), the tick events wake a reader well under the
  15.6 ms timer step, and API v2 calls (LPSCam_ReadBodyFrame with the v2 struct) still work.
"""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import math
import mmap
import os
import secrets
import statistics
import struct
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

if os.name == "nt":
    from lpscam_sdk.service_client import (  # noqa: E402
        _LPSCamBodyFrame,
        _LPSCamBodySlot,
        _LPSCamFrameMeta,
        _LPSCamMaskMeta,
        _LPSCamOpenConfig,
    )
    from tests.test_native_service import _ensure_native_built  # noqa: E402

LPSCAM_OK = 0
LPSCAM_ERR_INVALID_ARG = -1
LPSCAM_EYE_RIGHT, LPSCAM_EYE_LEFT = 0, 1
LPSCAM_ERR_NO_SERVICE = -2
LPSCAM_ERR_NO_FRAME = -4

# lpscam.h (API v3)
KINECT_JOINTS = 25
KINECT_BODIES = 6
TRACKED_MIN = 0.30
INFERRED_MIN = 0.10
FLAG_FLOOR_VALID, FLAG_FLOOR_ASSUMED = 0x1, 0x2
NOT_TRACKED, INFERRED, TRACKED = 0, 1, 2
HAND_UNKNOWN, HAND_NOT_TRACKED, HAND_OPEN, HAND_CLOSED, HAND_LASSO = 0, 1, 2, 3, 4
(SPINE_BASE, SPINE_MID, NECK, HEAD, SHOULDER_L, ELBOW_L, WRIST_L, HAND_L, SHOULDER_R, ELBOW_R, WRIST_R, HAND_R,
 HIP_L, KNEE_L, ANKLE_L, FOOT_L, HIP_R, KNEE_R, ANKLE_R, FOOT_R, SPINE_SHOULDER, HAND_TIP_L, THUMB_L, HAND_TIP_R,
 THUMB_R) = range(25)


class KinectJoint(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float),
                ("tracking_state", ctypes.c_uint32), ("confidence", ctypes.c_float),
                ("u", ctypes.c_float), ("v", ctypes.c_float), ("reserved", ctypes.c_uint32)]


class KinectOrientation(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("x", ctypes.c_float), ("y", ctypes.c_float), ("z", ctypes.c_float), ("w", ctypes.c_float)]


class KinectBody(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("is_tracked", ctypes.c_uint32), ("slot", ctypes.c_uint32), ("tracking_id", ctypes.c_uint64),
                ("hand_left_state", ctypes.c_uint32), ("hand_left_confidence", ctypes.c_uint32),
                ("hand_right_state", ctypes.c_uint32), ("hand_right_confidence", ctypes.c_uint32),
                ("depth_source", ctypes.c_uint32), ("presence_score", ctypes.c_float),
                ("energy_raw", ctypes.c_float), ("energy_norm", ctypes.c_float),
                ("reserved", ctypes.c_uint32 * 4),
                ("joints", KinectJoint * KINECT_JOINTS),
                ("orientations", KinectOrientation * KINECT_JOINTS)]


class KinectFrame(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("struct_size", ctypes.c_uint32), ("flags", ctypes.c_uint32), ("seq", ctypes.c_uint64),
                ("timestamp_us", ctypes.c_uint64), ("source_video_seq", ctypes.c_uint64),
                ("tracked_mask", ctypes.c_uint32), ("body_count", ctypes.c_uint32),
                ("provider_id", ctypes.c_uint32), ("inference_ms", ctypes.c_float),
                ("floor_clip_plane", ctypes.c_float * 4), ("body_frame_flags", ctypes.c_uint32),
                ("reserved", ctypes.c_uint32 * 3),
                ("bodies", KinectBody * KINECT_BODIES)]


# ------------------------------------------------------------------------------------------------ DLL binding
def _load_dll(path: Path) -> ctypes.CDLL:
    dll = ctypes.CDLL(str(path))
    vp = ctypes.c_void_p
    dll.LPSCam_GetApiVersion.restype = ctypes.c_uint32
    dll.LPSCam_Open.argtypes = [ctypes.POINTER(vp), ctypes.POINTER(_LPSCamOpenConfig)]
    dll.LPSCam_Open.restype = ctypes.c_int32
    dll.LPSCam_Close.argtypes = [vp]
    dll.LPSCam_Close.restype = None
    dll.LPSCam_EnableBodyTracking.argtypes = [vp, ctypes.c_uint32]
    dll.LPSCam_EnableBodyTracking.restype = ctypes.c_int32
    dll.LPSCam_ReadBodyFrame.argtypes = [vp, ctypes.POINTER(_LPSCamBodyFrame), ctypes.c_uint32]
    dll.LPSCam_ReadBodyFrame.restype = ctypes.c_int32
    dll.LPSCam_ReadSilhouetteMask.argtypes = [vp, ctypes.c_void_p, ctypes.c_uint32,
                                              ctypes.POINTER(_LPSCamMaskMeta), ctypes.c_uint32]
    dll.LPSCam_ReadSilhouetteMask.restype = ctypes.c_int32
    dll.LPSCam_ReadStereoYuy2.argtypes = [vp, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
                                          ctypes.POINTER(_LPSCamFrameMeta), ctypes.c_uint32]
    dll.LPSCam_ReadStereoYuy2.restype = ctypes.c_int32
    dll.LPSCam_ReadKinectBodies.argtypes = [vp, ctypes.POINTER(KinectFrame), ctypes.c_uint32]
    dll.LPSCam_ReadKinectBodies.restype = ctypes.c_int32
    dll.LPSCam_SetLed.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    dll.LPSCam_SetLed.restype = ctypes.c_int32
    dll.LPSCam_ReadColorBgr.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32,
                                        ctypes.c_void_p, ctypes.c_uint32]
    dll.LPSCam_ReadColorBgr.restype = ctypes.c_int32
    return dll


def _new_kinect_frame() -> KinectFrame:
    f = KinectFrame()
    f.struct_size = ctypes.sizeof(KinectFrame)
    return f


def _qpc_us() -> int:
    """Same clock and arithmetic as lpscam::monotonic_us() (service timestamps)."""
    k32 = ctypes.windll.kernel32
    f = ctypes.c_int64()
    t = ctypes.c_int64()
    k32.QueryPerformanceFrequency(ctypes.byref(f))
    k32.QueryPerformanceCounter(ctypes.byref(t))
    q, r = divmod(t.value, f.value)
    return q * 1_000_000 + (r * 1_000_000) // f.value


# ------------------------------------------------------------------------------------------------ fake service
VIDEO_MAGIC, BODY_MAGIC, PIPE_MAGIC = 0x3156504C, 0x3142504C, 0x3143504C
VIDEO_HDR, BODY_HDR = 64, 64
MAX_EYE = 1280 * 800 * 2
VIDEO_BYTES = VIDEO_HDR + 2 * MAX_EYE
SLOT_BYTES = ctypes.sizeof(_LPSCamBodySlot) if os.name == "nt" else 1112
SLOTS_OFF = BODY_HDR
MASK_OFF = SLOTS_OFF + 4 * SLOT_BYTES
BODY_BYTES = MASK_OFF + 320 * 240
SEQ_OFF = 16


class FakeService:
    """
    A scripted LPSCamService for one namespace: answers HELLO / ENABLE_BODY / SET_* / GET_STATUS on the control
    pipe, owns the Local\\ sections and (optionally) the frame tick events, and publishes frames on demand with the
    seqlock + tick protocol of lpscam_ipc.h.
    """

    def __init__(self, ns: str, with_ticks: bool = True, width: int = 640, height: int = 400):
        self.ns = ns
        self.width, self.height = width, height
        self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k = self.k32
        k.CreateEventW.argtypes = [ctypes.c_void_p, wt.BOOL, wt.BOOL, wt.LPCWSTR]
        k.CreateEventW.restype = wt.HANDLE
        k.SetEvent.argtypes = [wt.HANDLE]
        k.ResetEvent.argtypes = [wt.HANDLE]
        k.CloseHandle.argtypes = [wt.HANDLE]
        k.CreateNamedPipeW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD, wt.DWORD,
                                       ctypes.c_void_p]
        k.CreateNamedPipeW.restype = wt.HANDLE
        k.ConnectNamedPipe.argtypes = [wt.HANDLE, ctypes.c_void_p]
        k.ReadFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
        k.WriteFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
        k.DisconnectNamedPipe.argtypes = [wt.HANDLE]
        k.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
        k.CreateFileW.restype = wt.HANDLE

        self.video = mmap.mmap(-1, VIDEO_BYTES, tagname=f"Local\\LPSCamVideo_{ns}")
        self.body = mmap.mmap(-1, BODY_BYTES, tagname=f"Local\\LPSCamBody_{ns}")
        self.vseq = ctypes.c_uint64.from_buffer(self.video, SEQ_OFF)
        self.bseq = ctypes.c_uint64.from_buffer(self.body, SEQ_OFF)
        struct.pack_into("<IIII", self.video, 0, VIDEO_MAGIC, 1, VIDEO_HDR, 1)
        struct.pack_into("<IIIIIIII", self.video, 32, 0, 4, width, height, 60, 1, VIDEO_HDR, VIDEO_HDR + MAX_EYE)
        struct.pack_into("<IIII", self.body, 0, BODY_MAGIC, 1, BODY_HDR, 0)
        struct.pack_into("<II", self.body, 56, 320, 240)

        self.ticks = {"video": [None, None], "body": [None, None]}
        if with_ticks:
            for ch, name in (("video", "Video"), ("body", "Body")):
                for i in range(2):
                    self.ticks[ch][i] = k.CreateEventW(None, True, False, f"Local\\LPSCam{name}Tick{i}_{ns}")
        self.ready = {"video": k.CreateEventW(None, True, False, f"Local\\LPSCamVideoReady_{ns}"),
                      "body": k.CreateEventW(None, True, False, f"Local\\LPSCamBodyReady_{ns}")}
        self.pipe_name = f"\\\\.\\pipe\\LPSCamControl_{ns}"
        self._stop = False
        self.replies: list[tuple[float, int]] = []   # (delay in s, status) of the next answers; then 0 s, OK
        self._threads: list[threading.Thread] = []
        first = self._new_instance()  # created before returning: LPSCam_Open may run right away
        self._listener = threading.Thread(target=self._listen, args=(first,), daemon=True)
        self._listener.start()
        self.publish_video()

    # ---- control pipe
    def _new_instance(self):
        # PIPE_ACCESS_DUPLEX, PIPE_TYPE_MESSAGE | PIPE_READMODE_MESSAGE | PIPE_WAIT
        h = self.k32.CreateNamedPipeW(self.pipe_name, 0x3, 0x4 | 0x2, 255, 4096, 4096, 0, None)
        if h in (None, wt.HANDLE(-1).value):
            raise OSError(ctypes.get_last_error(), "CreateNamedPipeW failed")
        return h

    def _listen(self, h) -> None:
        k = self.k32
        while not self._stop:
            k.ConnectNamedPipe(h, None)  # ERROR_PIPE_CONNECTED is fine too
            if self._stop:
                k.CloseHandle(h)
                return
            t = threading.Thread(target=self._serve, args=(h,), daemon=True)
            t.start()
            self._threads.append(t)
            try:
                h = self._new_instance()
            except OSError:
                return

    def _serve(self, h) -> None:
        k = self.k32
        buf = ctypes.create_string_buffer(32)
        n = wt.DWORD()
        while not self._stop:
            if not k.ReadFile(h, buf, 32, ctypes.byref(n), None) or n.value != 32:
                break
            delay_s, status = self.replies.pop(0) if self.replies else (0.0, 0)
            time.sleep(delay_s)
            resp = struct.pack("<IIiIIIIIIIQ", PIPE_MAGIC, 1, status, 4, 1, self.width, self.height, 60, 0, 0,
                               self.vseq.value)
            k.WriteFile(h, resp, len(resp), ctypes.byref(n), None)
        k.DisconnectNamedPipe(h)
        k.CloseHandle(h)

    # ---- seqlock + ticks
    def _begin(self, seq) -> int:
        nxt = seq.value + 1
        if nxt % 2 == 0:
            nxt += 1
        seq.value = nxt
        return nxt

    def _end(self, ch: str, seq, nxt: int) -> int:
        stable = nxt + 1
        seq.value = stable
        k = self.k32
        k.SetEvent(self.ready[ch])
        t = self.ticks[ch]
        b = (stable >> 1) & 1
        if t[1 - b]:
            k.SetEvent(t[1 - b])
            k.ResetEvent(t[1 - b])
        if t[b]:
            k.SetEvent(t[b])
        return stable

    def publish_video(self, fill: int | None = None) -> int:
        nxt = self._begin(self.vseq)
        plane = self.width * self.height * 2
        if fill is not None:
            self.video[VIDEO_HDR:VIDEO_HDR + plane] = bytes([fill]) * plane
        struct.pack_into("<Q", self.video, 24, _qpc_us())
        return self._end("video", self.vseq, nxt)

    def publish_bodies(self, slots: list, tracked_mask: int | None = None, provider: int = 3,
                       mask_value: int = 0, timestamp_us: int | None = None) -> int:
        """slots: up to 4 _LPSCamBodySlot (or None). Returns the stable seq."""
        nxt = self._begin(self.bseq)
        mask_bits = 0
        raw = bytearray(4 * SLOT_BYTES)
        for i, s in enumerate(slots[:4]):
            if s is None:
                continue
            raw[i * SLOT_BYTES:(i + 1) * SLOT_BYTES] = bytes(s)
            if s.tracked:
                mask_bits |= 1 << i
        self.body[SLOTS_OFF:SLOTS_OFF + len(raw)] = bytes(raw)
        self.body[MASK_OFF:MASK_OFF + 320 * 240] = bytes([mask_value]) * (320 * 240)
        struct.pack_into("<QQIIIf", self.body, 24, _qpc_us() if timestamp_us is None else timestamp_us,
                         self.vseq.value,
                         mask_bits if tracked_mask is None else tracked_mask, 1, provider, 1.5)
        struct.pack_into("<I", self.body, 12, 0x2 | 0x1)
        return self._end("body", self.bseq, nxt)

    def close(self) -> None:
        self._stop = True
        k = self.k32
        h = k.CreateFileW(self.pipe_name, 0xC0000000, 0, None, 3, 0, None)  # unblock ConnectNamedPipe
        if h not in (None, wt.HANDLE(-1).value):
            k.CloseHandle(h)
        self._listener.join(2.0)
        for t in self._threads:
            t.join(2.0)
        for evs in self.ticks.values():
            for e in evs:
                if e:
                    k.CloseHandle(e)
        for e in self.ready.values():
            k.CloseHandle(e)
        del self.vseq, self.bseq
        self.video.close()
        self.body.close()


def make_slot(body_id: int = 1, vis=0.95, center=(0.0, 0.05, 2.1)) -> "_LPSCamBodySlot":
    """A standing synthetic person (same geometry as the service's fill_synthetic_body). vis: float or 33 values."""
    s = _LPSCamBodySlot()
    s.tracked = 1
    s.body_id = body_id
    s.depth_source = 1
    s.presence_score = 0.96
    s.center_x_m, s.center_y_m, s.depth_m = center
    s.energy_raw, s.energy_norm = 0.4, 0.4
    pts = {i: (0.50, 0.20, -0.05) for i in range(11)}
    pts.update({11: (0.42, 0.34, 0.0), 12: (0.58, 0.34, 0.0), 13: (0.35, 0.46, -0.04), 14: (0.65, 0.46, -0.04),
                15: (0.31, 0.56, -0.08), 16: (0.69, 0.56, -0.08), 17: (0.30, 0.60, -0.09), 18: (0.70, 0.60, -0.09),
                19: (0.29, 0.61, -0.09), 20: (0.71, 0.61, -0.09), 21: (0.32, 0.59, -0.09), 22: (0.68, 0.59, -0.09),
                23: (0.45, 0.56, 0.0), 24: (0.55, 0.56, 0.0), 25: (0.44, 0.74, 0.02), 26: (0.56, 0.74, 0.02),
                27: (0.44, 0.90, 0.04), 28: (0.56, 0.90, 0.04), 29: (0.43, 0.92, 0.05), 30: (0.57, 0.92, 0.05),
                31: (0.42, 0.95, 0.02), 32: (0.58, 0.95, 0.02)})
    vals = [vis] * 33 if isinstance(vis, (int, float)) else list(vis)
    for i, (x, y, z) in pts.items():
        s.landmarks[i].x, s.landmarks[i].y, s.landmarks[i].z = x, y, z
        s.landmarks[i].visibility = vals[i]
        s.landmarks[i].presence = 0.95
        s.world_landmarks[i].x = (x - 0.5) * 1.6
        s.world_landmarks[i].y = (0.55 - y) * 1.6
        s.world_landmarks[i].z = z
    return s


# ------------------------------------------------------------------------------------------------ Python port
def reference_kinect25(s) -> list[tuple[float, float, float, float]]:
    """Python port of convert_slot_to_kinect (kinect_body_mapping.hpp / kit example): (x, y, z, conf) per joint."""
    def lm(i):
        w, lmk = s.world_landmarks[i], s.landmarks[i]
        c = min(max(lmk.visibility, 0.0), 1.0) if math.isfinite(lmk.visibility) else 0.0
        return [w.x, w.y, w.z, c]

    def avg2(a, b):
        return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2, min(a[3], b[3])]

    def lerp(a, b, t):
        return [a[k] + (b[k] - a[k]) * t for k in range(3)] + [min(a[3], b[3])]

    def palm(i_idx, i_pinky, i_thumb):
        a, b, c = lm(i_idx), lm(i_pinky), lm(i_thumb)
        wa = 0.42 * a[3] if a[3] >= 0.25 else 0.0
        wb = 0.36 * b[3] if b[3] >= 0.25 else 0.0
        wc = 0.22 * c[3] if c[3] >= 0.28 else 0.0
        ws = wa + wb + wc
        if ws < 1e-6:
            return b if b[3] > a[3] else a
        pc = max([p[3] for p, wgt in ((a, wa), (b, wb), (c, wc)) if wgt > 0] + [0.0])
        return [(a[k] * wa + b[k] * wb + c[k] * wc) / ws for k in range(3)] + [pc]

    def hand_tip(wrist, hand, i_idx, i_pinky):
        d = [hand[k] - wrist[k] for k in range(3)]
        n = math.sqrt(sum(v * v for v in d))
        u = [v / n for v in d] if n > 1e-4 else [0.0, -1.0, 0.0]
        a, b = lm(i_idx), lm(i_pinky)
        if a[3] >= 0.30 or b[3] >= 0.30:
            t = [0.55 * (a[k] - wrist[k]) + 0.45 * (b[k] - wrist[k]) for k in range(3)]
            tn = math.sqrt(sum(v * v for v in t))
            if tn > 0.02:
                u = [v / tn for v in t]
        return [hand[k] + u[k] * 0.075 for k in range(3)] + [hand[3]]

    def thumb_pt(wrist, hand, i_thumb):
        t = lm(i_thumb)
        if t[3] >= 0.25:
            d = [t[k] - wrist[k] for k in range(3)]
            n = math.sqrt(sum(v * v for v in d))
            if n > 1e-4:
                sc = max(0.052, min(0.105, n)) / n
                return [wrist[k] + d[k] * sc for k in range(3)] + [min(hand[3], max(0.42, t[3]))]
        return [wrist[k] + (hand[k] - wrist[k]) * 0.65 for k in range(3)] + [hand[3]]

    sh_l, sh_r, hip_l, hip_r = lm(11), lm(12), lm(23), lm(24)
    sh_c, hip_c = avg2(sh_l, sh_r), avg2(hip_l, hip_r)
    head = avg2(avg2(lm(7), lm(8)), lm(0))
    hand_l, hand_r = palm(19, 17, 21), palm(20, 18, 22)
    wrist_l, wrist_r = lm(15), lm(16)
    def reach(a, b, t):
        return [a[i] + (b[i] - a[i]) * t for i in range(3)] + [b[3]]

    head = reach(sh_c, head, 1.17)
    k = [None] * 25
    k[SPINE_BASE], k[SPINE_MID], k[SPINE_SHOULDER] = hip_c, lerp(hip_c, sh_c, 0.573), sh_c
    k[HEAD], k[NECK] = head, lerp(sh_c, head, 0.315)
    k[SHOULDER_L], k[SHOULDER_R], k[ELBOW_L], k[ELBOW_R] = sh_l, sh_r, lm(13), lm(14)
    k[WRIST_L], k[WRIST_R], k[HAND_L], k[HAND_R] = wrist_l, wrist_r, hand_l, hand_r
    k[HAND_TIP_L], k[HAND_TIP_R] = hand_tip(wrist_l, hand_l, 19, 17), hand_tip(wrist_r, hand_r, 20, 18)
    k[THUMB_L], k[THUMB_R] = thumb_pt(wrist_l, hand_l, 21), thumb_pt(wrist_r, hand_r, 22)
    k[HIP_L], k[HIP_R], k[KNEE_L], k[KNEE_R] = reach(hip_c, hip_l, 0.65), reach(hip_c, hip_r, 0.65), lm(25), lm(26)
    k[ANKLE_L], k[ANKLE_R], k[FOOT_L], k[FOOT_R] = lm(27), lm(28), lm(31), lm(32)
    ref = [(sh_l[i] + sh_r[i] + hip_l[i] + hip_r[i]) / 4 for i in range(3)]
    return [(-(s.center_x_m + p[0] - ref[0]), s.center_y_m + p[1] - ref[1], s.depth_m + p[2] - ref[2], p[3])
            for p in k]


# Standing person who faces the camera, BlazePose world landmarks (x = image right, so the anatomical left is
# positive; y up; z away from the camera), metres.
FRONTAL_POSE = {
    0: (0.0, 0.70, -0.12), 7: (0.08, 0.70, 0.0), 8: (-0.08, 0.70, 0.0),
    11: (0.19, 0.50, 0.01), 12: (-0.18, 0.51, -0.01), 13: (0.25, 0.22, 0.02), 14: (-0.24, 0.23, 0.01),
    15: (0.27, -0.03, -0.05), 16: (-0.26, -0.02, -0.06), 17: (0.27, -0.11, -0.04), 18: (-0.26, -0.10, -0.05),
    19: (0.26, -0.12, -0.08), 20: (-0.25, -0.11, -0.09), 21: (0.24, -0.07, -0.09), 22: (-0.23, -0.06, -0.10),
    23: (0.10, 0.0, 0.0), 24: (-0.10, 0.0, 0.0), 25: (0.11, -0.42, -0.02), 26: (-0.11, -0.42, -0.02),
    27: (0.11, -0.82, 0.03), 28: (-0.11, -0.82, 0.03), 31: (0.13, -0.88, -0.10), 32: (-0.13, -0.88, -0.10),
}


def pose_slot(changes: dict | None = None, body_id: int = 1, low: tuple = (), low_vis: float = 0.05):
    """FRONTAL_POSE with some landmarks moved; `low` landmarks get a low visibility and presence."""
    s = make_slot(body_id=body_id)
    pose = {**{i: FRONTAL_POSE[0] for i in range(33)}, **FRONTAL_POSE, **(changes or {})}
    for i, (x, y, z) in pose.items():
        s.world_landmarks[i].x, s.world_landmarks[i].y, s.world_landmarks[i].z = x, y, z
    for i in low:
        s.landmarks[i].visibility = s.landmarks[i].presence = low_vis
    return s


def _twisted_left_hand(deg: float) -> dict:
    """Left index / pinky turned by `deg` around the vertical through the wrist (forearm roll)."""
    wx, wy, wz = FRONTAL_POSE[15]
    c, si = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return {19: (wx + 0.04 * c, wy - 0.09, wz + 0.04 * si), 17: (wx - 0.03 * c, wy - 0.08, wz - 0.03 * si)}


NAN = float("nan")
ORIENTATION_POSES = {
    "arms_down": {},
    "t_pose": {13: (0.47, 0.50, 0.0), 15: (0.72, 0.50, -0.01), 17: (0.80, 0.48, 0.0), 19: (0.81, 0.51, -0.02),
               21: (0.76, 0.52, -0.05),
               14: (-0.46, 0.51, 0.0), 16: (-0.71, 0.51, -0.01), 18: (-0.79, 0.49, 0.0), 20: (-0.80, 0.52, -0.02),
               22: (-0.75, 0.53, -0.05)},
    "right_arm_raised": {14: (-0.22, 0.79, 0.0), 16: (-0.20, 1.04, -0.03), 18: (-0.17, 1.12, -0.02),
                         20: (-0.21, 1.13, -0.04), 22: (-0.24, 1.08, -0.05)},
    "arms_crossed": {13: (0.20, 0.25, -0.12), 15: (-0.06, 0.32, -0.27), 17: (-0.13, 0.31, -0.26),
                     19: (-0.14, 0.35, -0.28), 21: (-0.10, 0.37, -0.29),
                     14: (-0.20, 0.24, -0.10), 16: (0.07, 0.28, -0.22), 18: (0.14, 0.26, -0.21),
                     20: (0.15, 0.30, -0.23), 22: (0.11, 0.32, -0.24)},
    "bent_knees": {25: (0.20, -0.18, -0.36), 26: (-0.20, -0.18, -0.36), 27: (0.16, -0.55, -0.12),
                   28: (-0.16, -0.55, -0.12), 31: (0.20, -0.60, -0.26), 32: (-0.20, -0.60, -0.26)},
    "turned_to_the_side": {11: (0.02, 0.50, 0.19), 12: (-0.02, 0.50, -0.19), 23: (0.01, 0.0, 0.10),
                           24: (-0.01, 0.0, -0.10), 0: (-0.12, 0.70, 0.0), 7: (0.0, 0.70, 0.08),
                           8: (0.0, 0.70, -0.08)},
    "arm_towards_the_camera": {13: (0.19, 0.50, -0.27), 15: (0.19, 0.50, -0.52), 17: (0.17, 0.50, -0.60),
                               19: (0.21, 0.50, -0.61), 21: (0.22, 0.52, -0.56)},
    "palm_flipped": _twisted_left_hand(180.0),       # past the 85 degree twist limit
    "zero_length_bones": {15: FRONTAL_POSE[13], 27: FRONTAL_POSE[25]},
}


def reference_orientations(module, slot, joints, smoother=None, dt=None) -> list[tuple[float, float, float, float]]:
    """build_durango_body25 on the joints the DLL returned (its own derived-joint step is bypassed)."""
    world = [SimpleNamespace(x=w.x, y=-w.y, z=w.z) for w in slot.world_landmarks]  # MediaPipe: y down
    norm = [SimpleNamespace(visibility=lm.visibility, presence=lm.presence) for lm in slot.landmarks]
    j25 = [(j.x, j.y, j.z, j.confidence) for j in joints]
    with mock.patch.object(module, "refresh_derived_joints", return_value=j25):
        body = module.build_durango_body25(j25, world, norm, scale=1.0, depth_gain=1.0,
                                           hand_quat_smoother=smoother, dt=dt)
    return body["orientations"]


def expected_state(conf: float) -> int:
    if not conf >= INFERRED_MIN:
        return NOT_TRACKED
    return TRACKED if conf >= TRACKED_MIN else INFERRED


# ------------------------------------------------------------------------------------------------ tests
@unittest.skipUnless(os.name == "nt", "PSCamera10.dll is Windows only")
class TestPSCamera10FakeService(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.native_dir = _ensure_native_built()
        cls.dll = _load_dll(cls.native_dir / "PSCamera10.dll")

    def setUp(self) -> None:
        self.ns = f"ut_ps10_{secrets.token_hex(4)}"
        self._env = mock.patch.dict(os.environ, {"LPSCAM_IPC_NAMESPACE": self.ns})
        self._env.start()
        self.addCleanup(self._env.stop)

    def _open(self, svc: FakeService, body: bool = True):
        h = ctypes.c_void_p()
        self.assertEqual(self.dll.LPSCam_Open(ctypes.byref(h), None), LPSCAM_OK)
        self.addCleanup(self.dll.LPSCam_Close, h)
        if body:
            self.assertEqual(self.dll.LPSCam_EnableBodyTracking(h, 1), LPSCAM_OK)
        return h

    def _service(self, **kw) -> FakeService:
        svc = FakeService(self.ns, **kw)
        self.addCleanup(svc.close)
        return svc

    def test_api_version_and_export(self):
        self.assertEqual(self.dll.LPSCam_GetApiVersion(), 3)
        self.assertEqual(ctypes.sizeof(KinectFrame), 7664)
        self.assertEqual(ctypes.sizeof(KinectBody), 1264)
        self.assertEqual(ctypes.sizeof(KinectJoint), 32)
        self.assertEqual(ctypes.sizeof(KinectOrientation), 16)

    def test_preview_draws_the_joints_and_states_of_the_dll(self):
        """LPSCam Preview rebuilds the 25 joints from the landmarks: same image points and states as the real DLL."""
        from ui.pages.body_page import INFERRED_MIN_CONF, TRACKED_MIN_CONF, kinect_image_joints

        svc = self._service()
        h = self._open(svc)
        rng = np.random.default_rng(5)
        for _ in range(12):
            slot = make_slot(body_id=1, vis=[float(v) for v in rng.uniform(0.0, 1.0, 33)])
            for q in slot.landmarks:
                q.x, q.y = q.x + rng.normal(0, 0.02), q.y + rng.normal(0, 0.02)
            slot.landmarks[int(rng.integers(33))].visibility = float("nan")
            svc.publish_bodies([slot, None, None, None], tracked_mask=1)
            f = _new_kinect_frame()
            self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 500), LPSCAM_OK)
            got = kinect_image_joints(np.array([(q.x, q.y, q.z, q.visibility, q.presence) for q in slot.landmarks]))
            for j, (u, v, c) in enumerate(got):
                jt = f.bodies[0].joints[j]
                for a, b in ((u, jt.u), (v, jt.v), (c, jt.confidence)):
                    self.assertAlmostEqual(a, b, places=5, msg=f"joint {j}")
                state = TRACKED if c >= TRACKED_MIN_CONF else INFERRED if c >= INFERRED_MIN_CONF else NOT_TRACKED
                self.assertEqual(state, jt.tracking_state, f"joint {j}")

    def test_proportions_of_a_kinect_v2(self):
        """Hips, spine, neck and head sit where a Kinect v2 puts them; the shoulders and the torso do not move."""
        svc = self._service()
        h = self._open(svc)
        slot = pose_slot()
        svc.publish_bodies([slot, None, None, None], tracked_mask=1)
        f = _new_kinect_frame()
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 500), LPSCAM_OK)
        p = [(j.x, j.y, j.z) for j in f.bodies[0].joints]
        w = [(-q.x, q.y, q.z) for q in slot.world_landmarks]
        self.assertAlmostEqual(math.dist(p[HIP_L], p[HIP_R]), 0.65 * math.dist(w[23], w[24]), places=5)
        self.assertAlmostEqual(math.dist(p[SHOULDER_L], p[SHOULDER_R]), math.dist(w[11], w[12]), places=5)
        torso = math.dist(p[SPINE_BASE], p[SPINE_SHOULDER])
        self.assertAlmostEqual(math.dist(p[SPINE_BASE], p[SPINE_MID]) / torso, 0.573, places=4)
        self.assertAlmostEqual(math.dist(p[SPINE_SHOULDER], p[NECK]) / math.dist(p[SPINE_SHOULDER], p[HEAD]), 0.315, places=4)
        for k in range(3):   # the hips stay centred on SpineBase
            self.assertAlmostEqual((p[HIP_L][k] + p[HIP_R][k]) / 2, p[SPINE_BASE][k], places=5)

    def test_joint_order_states_thresholds_and_ids(self):
        svc = self._service()
        h = self._open(svc)
        vis = [0.95] * 33
        # Directly mapped joints probe the thresholds: (landmark, value) -> joint
        probes = {13: 0.30, 14: 0.2999, 25: 0.10, 26: 0.0999, 27: 0.31, 28: float("nan")}
        for i, v in probes.items():
            vis[i] = v
        vis[19] = vis[17] = vis[21] = 0.05   # left palm points lost -> HandLeft NotTracked
        a = make_slot(body_id=7, vis=vis)
        b = make_slot(body_id=12, center=(0.6, 0.05, 2.5))
        not_in_mask = make_slot(body_id=99)
        seq = svc.publish_bodies([a, None, b, not_in_mask], tracked_mask=0b0101)

        f = _new_kinect_frame()
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 500), LPSCAM_OK)
        self.assertEqual(f.seq, seq)
        self.assertEqual(f.body_count, 6)
        self.assertEqual(f.tracked_mask, 0b0101)
        self.assertEqual(f.provider_id, 3)
        self.assertEqual(f.flags, FLAG_FLOOR_ASSUMED)  # the default floor, never reported as measured
        self.assertFalse(f.flags & FLAG_FLOOR_VALID)
        for got, want in zip(f.floor_clip_plane, (0.0, 1.0, 0.0, 1.05), strict=True):
            self.assertAlmostEqual(got, want, places=6)
        self.assertEqual([f.bodies[i].is_tracked for i in range(6)], [1, 0, 1, 0, 0, 0])
        self.assertEqual([f.bodies[i].slot for i in range(6)], list(range(6)))
        self.assertEqual(f.bodies[0].tracking_id, 7)
        self.assertEqual(f.bodies[2].tracking_id, 12)
        for i in (1, 3, 4, 5):  # untracked: zeroes (slot 3 is tracked in its slot but not in tracked_mask)
            body = f.bodies[i]
            self.assertEqual(body.tracking_id, 0)
            self.assertTrue(all(body.joints[j].tracking_state == NOT_TRACKED for j in range(25)))
            self.assertTrue(all(body.joints[j].x == 0.0 for j in range(25)))

        body = f.bodies[0]
        ref = reference_kinect25(a)
        for j in range(25):
            jt = body.joints[j]
            rx, ry, rz, rc = ref[j]
            if math.isfinite(rx):
                self.assertAlmostEqual(jt.x, rx, places=5, msg=f"joint {j}")
                self.assertAlmostEqual(jt.y, ry, places=5, msg=f"joint {j}")
                self.assertAlmostEqual(jt.z, rz, places=5, msg=f"joint {j}")
            self.assertEqual(jt.tracking_state, expected_state(jt.confidence), f"joint {j}")
        self.assertEqual(body.joints[ELBOW_L].tracking_state, TRACKED)        # 0.30
        self.assertEqual(body.joints[ELBOW_R].tracking_state, INFERRED)       # 0.2999
        self.assertEqual(body.joints[KNEE_L].tracking_state, INFERRED)        # 0.10
        self.assertEqual(body.joints[KNEE_R].tracking_state, NOT_TRACKED)     # 0.0999
        self.assertEqual(body.joints[ANKLE_L].tracking_state, TRACKED)        # 0.31
        self.assertEqual(body.joints[ANKLE_R].tracking_state, NOT_TRACKED)    # NaN
        self.assertEqual(body.joints[ANKLE_R].confidence, 0.0)
        # Axes: Kinect +X = sensor's left = the player's left side of an unmirrored image; +Y up
        self.assertGreater(body.joints[SHOULDER_L].x, body.joints[SHOULDER_R].x)
        self.assertGreater(body.joints[HEAD].y, body.joints[NECK].y)
        self.assertGreater(body.joints[NECK].y, body.joints[SPINE_SHOULDER].y)
        self.assertGreater(body.joints[SPINE_SHOULDER].y, body.joints[SPINE_MID].y)
        self.assertGreater(body.joints[SPINE_MID].y, body.joints[SPINE_BASE].y)
        self.assertGreater(body.joints[SPINE_BASE].y, body.joints[FOOT_L].y)
        self.assertAlmostEqual(body.joints[SPINE_MID].z, 2.1, delta=0.1)
        # Hands: Unknown (no classifier yet) while seen, NotTracked when the Hand joint is NotTracked; always Low
        valid = {HAND_UNKNOWN, HAND_NOT_TRACKED, HAND_OPEN, HAND_CLOSED, HAND_LASSO}
        for i in range(6):
            bb = f.bodies[i]
            self.assertIn(bb.hand_left_state, valid)
            self.assertIn(bb.hand_right_state, valid)
            self.assertIn(bb.hand_left_confidence, (0, 1))
        self.assertEqual(body.joints[HAND_L].tracking_state, NOT_TRACKED)
        self.assertEqual(body.hand_left_state, HAND_NOT_TRACKED)
        self.assertEqual(body.hand_right_state, HAND_UNKNOWN)
        self.assertEqual(f.bodies[2].hand_left_state, HAND_UNKNOWN)

        # Separate cursor: the same frame is still new for LPSCam_ReadBodyFrame (v2 call)
        bf = _LPSCamBodyFrame()
        bf.struct_size = ctypes.sizeof(_LPSCamBodyFrame)
        self.assertEqual(self.dll.LPSCam_ReadBodyFrame(h, ctypes.byref(bf), 0), LPSCAM_OK)
        self.assertEqual(bf.seq, seq)
        self.assertEqual(bf.bodies[0].body_id, 7)
        # ...and consumed for the Kinect cursor
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 0), LPSCAM_ERR_NO_FRAME)

        small = KinectFrame()
        small.struct_size = ctypes.sizeof(KinectFrame) - 1
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(small), 0), LPSCAM_ERR_INVALID_ARG)

    # ---- joint orientations
    def _reference_module(self):
        from tests.test_skalitz_parity import _legacy_module

        mod = _legacy_module("skalitz.kinematics.durango_body25")
        if mod is None:
            self.skipTest("LegacyPSCam_Sensor reference not available")
        return mod

    def _read(self, h, svc, slots, **kw) -> KinectFrame:
        svc.publish_bodies(slots, **kw)
        f = _new_kinect_frame()
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 500), LPSCAM_OK)
        for i in range(4):
            if f.bodies[i].is_tracked:
                for j, q in enumerate(f.bodies[i].orientations):
                    self.assertAlmostEqual(math.sqrt(q.x ** 2 + q.y ** 2 + q.z ** 2 + q.w ** 2), 1.0, places=5,
                                           msg=f"slot {i} joint {j}")  # NaN fails too
        return f

    def _assert_quats(self, got, want, msg: str, tol: float = 1e-4) -> None:
        for j, (a, b) in enumerate(zip(got, want, strict=True)):
            q = (a.x, a.y, a.z, a.w)
            err = min(max(abs(u - v) for u, v in zip(q, b, strict=True)),
                      max(abs(u + v) for u, v in zip(q, b, strict=True)))
            self.assertLess(err, tol, f"{msg} joint {j}: dll={q} ref={b}")

    def test_orientations_match_python_reference(self):
        ref = self._reference_module()
        svc = self._service()
        cases = {name: pose_slot(ch) for name, ch in ORIENTATION_POSES.items()}
        cases["low_confidence_joints"] = pose_slot(low=(13, 17, 19, 21, 26, 28, 32))  # still follow the geometry
        cases["one_finger_point"] = pose_slot(_twisted_left_hand(60.0), low=(17,))
        cases["fingers_just_below"] = pose_slot(_twisted_left_hand(60.0), low=(17, 19), low_vis=0.349)
        cases["fingers_just_above"] = pose_slot(_twisted_left_hand(60.0), low=(17, 19), low_vis=0.351)
        cases["synthetic_body"] = make_slot()
        for name, slot in cases.items():
            with self.subTest(pose=name):
                h = self._open(svc)  # a fresh handle: no filter history
                body = self._read(h, svc, [slot]).bodies[0]
                self._assert_quats(body.orientations, reference_orientations(ref, slot, body.joints), name)

    def test_orientation_axes_of_a_person_facing_the_camera(self):
        svc = self._service()
        h = self._open(svc)
        body = self._read(h, svc, [pose_slot()]).bodies[0]
        # Same axes as the reference's NEUTRAL_POSE: facing the camera, the anatomical left is at -X
        self.assertLess(body.joints[SHOULDER_L].x, body.joints[SHOULDER_R].x)
        q = body.orientations[SPINE_MID]
        self.assertGreater(abs(q.w), 0.99)

        def bone_axis(q):  # rotates (0, 1, 0)
            return (2 * (q.x * q.y - q.w * q.z), 1 - 2 * (q.x ** 2 + q.z ** 2), 2 * (q.y * q.z + q.w * q.x))

        for parent, child in ((SPINE_BASE, SPINE_MID), (SHOULDER_L, ELBOW_L), (HIP_R, KNEE_R), (HAND_R, HAND_TIP_R)):
            a, b = body.joints[parent], body.joints[child]
            d = (b.x - a.x, b.y - a.y, b.z - a.z)
            n = math.sqrt(sum(v * v for v in d))
            for got, want in zip(bone_axis(body.orientations[child]), d, strict=True):
                self.assertAlmostEqual(got, want / n, places=4)

    def test_orientations_with_non_finite_joints_are_identity(self):
        svc = self._service()
        h = self._open(svc)
        body = self._read(h, svc, [pose_slot({25: (NAN, 0.0, 0.0), 15: (0.0, float("inf"), 0.0)})]).bodies[0]

        def is_identity(j):
            q = body.orientations[j]
            return (q.x, q.y, q.z, q.w) == (0.0, 0.0, 0.0, 1.0)

        for j in (KNEE_L, ANKLE_L, WRIST_L, HAND_L, THUMB_L):
            self.assertTrue(is_identity(j), j)
        for j in (KNEE_R, WRIST_R, HAND_R):
            self.assertFalse(is_identity(j), j)
        # Every joint lost (no finite anchor): all identity, nothing NaN
        s = pose_slot()
        s.depth_m = NAN
        body = self._read(h, svc, [s]).bodies[0]
        self.assertTrue(all(is_identity(j) for j in range(25)))

    def test_hand_orientation_filter_follows_reference_and_resets(self):
        ref = self._reference_module()
        svc = self._service()
        h = self._open(svc)
        smoothers = [ref.HandQuaternionSmoother(), ref.HandQuaternionSmoother()]
        t = 5_000_000
        prev_t = None
        # Frame steps in us: 60 / 30 fps, a duplicate stamp (dt falls back to 1/30), below and above the dt clamps
        steps = [16_667] * 6 + [33_333] * 4 + [0, 1_000, 400_000, 16_667]
        filtered = 0
        for n, step in enumerate(steps):
            t += step
            dt = None if prev_t is None else (t - prev_t) / 1e6
            prev_t = t
            slots = [pose_slot(_twisted_left_hand(35.0 * (n % 3)), body_id=4),
                     pose_slot(_twisted_left_hand(-6.0 * n), body_id=9)]
            f = self._read(h, svc, slots, timestamp_us=t)
            for i in range(2):
                body = f.bodies[i]
                want = reference_orientations(ref, slots[i], body.joints, smoothers[i], dt)
                self._assert_quats(body.orientations, want, f"frame {n} slot {i}")
                raw = reference_orientations(ref, slots[i], body.joints)
                filtered += max(abs(a - b) for a, b in zip(raw[HAND_L], want[HAND_L], strict=True)) > 0.01
        self.assertGreater(filtered, 5, "the poses must exercise the filter")

        turned = pose_slot(_twisted_left_hand(70.0), body_id=4)

        def frame(slots, step=16_667, handle=h, **kw):
            nonlocal t
            t += step
            return self._read(handle, svc, slots, timestamp_us=t, **kw).bodies

        def assert_filtered(body, slot, expected: bool, msg: str):
            raw = reference_orientations(ref, slot, body.joints)
            q = body.orientations[HAND_L]
            dot = abs(sum(a * b for a, b in zip((q.x, q.y, q.z, q.w), raw[HAND_L], strict=True)))
            if expected:
                self.assertLess(dot, 0.9999, msg)
            else:
                self._assert_quats(body.orientations, raw, msg)

        base = pose_slot(_twisted_left_hand(0.0), body_id=4)
        frame([base, base])
        assert_filtered(frame([turned, base])[0], turned, True, "same id keeps the filter")
        frame([base, base])
        other = pose_slot(_twisted_left_hand(70.0), body_id=5)
        b = frame([other, turned])
        assert_filtered(b[0], other, False, "a new tracking id starts over")
        assert_filtered(b[1], turned, True, "the other slot keeps its own state")
        frame([base])
        frame([None, base])
        assert_filtered(frame([turned])[0], turned, False, "slot loss starts over")
        frame([base])
        assert_filtered(frame([turned], step=1_200_000)[0], turned, False, "a gap over 1 s starts over")
        # Another handle has its own state
        frame([base])
        h2 = self._open(svc)
        f2 = _new_kinect_frame()
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h2, ctypes.byref(f2), 500), LPSCAM_OK)
        svc.publish_bodies([base], timestamp_us=t + 1000)
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h2, ctypes.byref(f2), 500), LPSCAM_OK)
        h3 = self._open(svc)
        assert_filtered(frame([turned], handle=h3)[0], turned, False, "a new handle has no history")
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h2, ctypes.byref(f2), 500), LPSCAM_OK)
        assert_filtered(f2.bodies[0], turned, True, "the older handle keeps its history")
        # Idle state (provider NONE: tracking switched off) drops the history
        frame([base])
        svc.publish_bodies([], provider=0)
        idle = _new_kinect_frame()
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(idle), 0), LPSCAM_ERR_NO_FRAME)
        assert_filtered(frame([turned])[0], turned, False, "idle starts over")

    def test_held_confidence_keeps_joint_tracked_through_dip(self):
        """Real ConfidenceHoldCpp output (parity_cli) through the DLL threshold: raw 0.2 dip, published held."""
        from tests.test_skalitz_parity import _build_parity_cli, _run_cli_feed

        cli = _build_parity_cli()
        dt = 1.0 / 60.0
        frames = [(dt, 0.5, 0.5, 0.9)] * 60 + [(dt, 0.5, 0.5, 0.2)] * 12 + [(dt, 0.5, 0.5, 0.9)] * 5
        nums = [len(frames)]
        for fr in frames:
            nums.extend(fr)
        published = _run_cli_feed(cli, "--feed-confidence-hold", nums)["published"]

        svc = self._service()
        h = self._open(svc)
        states_held, states_raw = [], []
        f = _new_kinect_frame()
        for raw, held in zip([fr[3] for fr in frames], published, strict=True):
            for value, out in ((held, states_held), (raw, states_raw)):
                vis = [0.95] * 33
                vis[15] = value  # LEFT_WRIST -> WristLeft
                svc.publish_bodies([make_slot(vis=vis)])
                self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 500), LPSCAM_OK)
                out.append(f.bodies[0].joints[WRIST_L].tracking_state)
        dip = slice(60, 72)
        self.assertTrue(all(s == TRACKED for s in states_held[dip]), states_held[dip])
        self.assertTrue(all(s == INFERRED for s in states_raw[dip]), states_raw[dip])  # what raw would give
        self.assertEqual(set(states_held), {TRACKED})

    def test_late_answer_is_not_taken_for_the_next_one(self):
        """A control call that gave up waiting still gets its answer later: the next call must not read it."""
        svc = self._service()
        h = self._open(svc, body=False)
        svc.replies = [(3.4, -7)]                                            # the DLL waits 3 s
        self.assertEqual(self.dll.LPSCam_SetLed(h, 1), LPSCAM_ERR_NO_SERVICE)
        self.assertEqual(self.dll.LPSCam_SetLed(h, 0), LPSCAM_OK)
        svc.replies = [(0.0, -7)]
        self.assertEqual(self.dll.LPSCam_SetLed(h, 1), -7)                    # and they stay in step

    def test_bgr_conversion_is_exact(self):
        """The vector path of LPSCam_ReadColorBgr against the integer formula, every (y, u, v) region covered."""
        svc = self._service()
        h = self._open(svc, body=False)
        rng = np.random.default_rng(5)
        plane = rng.integers(0, 256, (400, 320, 4), dtype=np.uint8)          # Y0 U Y1 V
        plane[:256, :256, 1] = np.arange(256)[:, None]                       # every (u, v) pair...
        plane[:256, :256, 3] = np.arange(256)[None, :]
        plane[:128, :, 0], plane[128:256, :, 0] = 0, 255                     # ...with the clamping at both ends
        svc.video[VIDEO_HDR:VIDEO_HDR + plane.nbytes] = plane.tobytes()
        svc.video[VIDEO_HDR + MAX_EYE:VIDEO_HDR + MAX_EYE + plane.nbytes] = plane[::-1].tobytes()
        fn = self.dll.LPSCam_ReadColorBgr
        for eye, src in ((LPSCAM_EYE_LEFT, plane), (LPSCAM_EYE_RIGHT, plane[::-1])):
            svc.publish_video()                                              # one frame per read
            out = np.zeros((400, 640, 3), dtype=np.uint8)
            rc = fn(h, eye, out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), out.nbytes, None, 500)
            self.assertEqual(rc, LPSCAM_OK)
            s = src.astype(np.int32)
            u, v = s[..., 1] - 128, s[..., 3] - 128
            off = np.stack([(454 * u) >> 8, (-88 * u - 183 * v) >> 8, (359 * v) >> 8], axis=-1)
            want = np.empty((400, 640, 3), dtype=np.int32)
            want[:, 0::2], want[:, 1::2] = s[..., 0:1] + off, s[..., 2:3] + off
            np.testing.assert_array_equal(out, np.clip(want, 0, 255).astype(np.uint8))

    def test_cpu_checks_can_say_yes(self):
        """__builtin_cpu_supports() is always 0 with this toolchain: the fast colour conversion was never used."""
        users = [p.name for p in (ROOT_DIR / "native").rglob("*.[ch]pp")
                 if "= __builtin_cpu_supports(" in p.read_text(encoding="utf-8", errors="replace")]
        self.assertEqual(users, [])

    def test_reads_are_all_or_nothing(self):
        svc = self._service()
        h = self._open(svc)
        svc.publish_bodies([make_slot()])
        f = _new_kinect_frame()
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 500), LPSCAM_OK)

        # A write in progress (odd seq) with half-written data: nothing may reach the caller's buffers
        svc.bseq.value = svc.bseq.value + 1
        svc.body[SLOTS_OFF:SLOTS_OFF + 64] = b"\xEE" * 64
        sentinel_k = _new_kinect_frame()
        ctypes.memset(ctypes.addressof(sentinel_k) + 4, 0x5A, ctypes.sizeof(KinectFrame) - 4)
        before = bytes(sentinel_k)
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(sentinel_k), 0), LPSCAM_ERR_NO_FRAME)
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(sentinel_k), 30), LPSCAM_ERR_NO_FRAME)
        self.assertEqual(bytes(sentinel_k), before)
        bf = _LPSCamBodyFrame()
        bf.struct_size = ctypes.sizeof(bf)
        ctypes.memset(ctypes.addressof(bf) + 4, 0x5A, ctypes.sizeof(bf) - 4)
        before = bytes(bf)
        self.assertEqual(self.dll.LPSCam_ReadBodyFrame(h, ctypes.byref(bf), 0), LPSCAM_ERR_NO_FRAME)
        self.assertEqual(bytes(bf), before)
        mask = (ctypes.c_uint8 * (320 * 240))(*([0x5A] * (320 * 240)))
        meta = _LPSCamMaskMeta()
        meta.struct_size = ctypes.sizeof(meta)
        self.assertEqual(self.dll.LPSCam_ReadSilhouetteMask(h, mask, len(mask), ctypes.byref(meta), 0),
                         LPSCAM_ERR_NO_FRAME)
        self.assertEqual(set(bytes(mask)), {0x5A})
        svc.bseq.value = svc.bseq.value + 1  # writer "finishes"
        self.assertEqual(self.dll.LPSCam_ReadSilhouetteMask(h, mask, len(mask), ctypes.byref(meta), 0), LPSCAM_OK)

        # Torn copies: a writer that keeps rewriting the 2 MB video plane while the reader polls (timeout 0).
        # Every OK frame must be uniform (one fill value) and every NO_FRAME must leave the sentinel untouched.
        plane = svc.width * svc.height * 2
        stop = threading.Event()

        def writer():
            v = 0
            while not stop.is_set():
                nxt = svc._begin(svc.vseq)
                v = (v + 1) % 200
                svc.video[VIDEO_HDR:VIDEO_HDR + plane // 2] = bytes([v]) * (plane // 2)
                svc.video[VIDEO_HDR + plane // 2:VIDEO_HDR + plane] = bytes([v]) * (plane // 2)
                svc._end("video", svc.vseq, nxt)
                if v % 4 == 0:
                    time.sleep(0.002)  # a stable window now and then, so some reads complete

        buf = (ctypes.c_uint8 * MAX_EYE)()
        vmeta = _LPSCamFrameMeta()
        vmeta.struct_size = ctypes.sizeof(vmeta)
        t = threading.Thread(target=writer, daemon=True)
        t.start()
        ok = miss = 0
        try:
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline:
                ctypes.memset(buf, 0xFF, plane)
                rc = self.dll.LPSCam_ReadStereoYuy2(h, buf, MAX_EYE, None, 0, ctypes.byref(vmeta), 0)
                data = ctypes.string_at(buf, plane)
                if rc == LPSCAM_OK:
                    ok += 1
                    first = data[0]
                    self.assertNotEqual(first, 0xFF)
                    self.assertEqual(data.count(first), plane, "torn frame delivered as OK")
                else:
                    self.assertEqual(rc, LPSCAM_ERR_NO_FRAME)
                    miss += 1
                    self.assertEqual(data.count(0xFF), plane, "failed read wrote into the caller's buffer")
        finally:
            stop.set()
            t.join(2.0)
        self.assertGreater(ok, 0, f"ok={ok} miss={miss}")

    def _wake_latencies(self, svc, h, n: int = 12) -> list[float]:
        out: list[float] = []
        f = _new_kinect_frame()
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 0), LPSCAM_ERR_NO_FRAME)
        for _ in range(n):
            res = {}

            def reader():
                rc = self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 2000)
                res["t1"] = time.perf_counter()
                res["rc"] = rc

            t = threading.Thread(target=reader)
            t.start()
            time.sleep(0.03)  # the reader is blocked inside the DLL
            t0 = time.perf_counter()
            svc.publish_bodies([make_slot()])
            t.join(3.0)
            self.assertEqual(res.get("rc"), LPSCAM_OK)
            out.append((res["t1"] - t0) * 1000.0)
        return out

    def test_blocked_read_wakes_on_tick_event(self):
        svc = self._service()
        h = self._open(svc)
        lat = self._wake_latencies(svc, h)
        # Sleep-step polling at the default 15.6 ms timer resolution averaged ~8 ms; the tick event wakes at once
        # (the measurement includes Python thread hand-off and GIL re-acquisition, hence the loose bound).
        self.assertLess(statistics.median(lat), 5.0, lat)

    def test_fallback_without_tick_events(self):
        svc = self._service(with_ticks=False)
        h = self._open(svc)
        lat = self._wake_latencies(svc, h, n=8)
        self.assertLess(statistics.median(lat), 8.0, lat)  # 1 ms high-resolution poll

    def test_odd_seq_with_reader_one_frame_behind_does_not_spin(self):
        # Reader consumed S - 2 and missed S, then seq is parked odd (service restart / killed mid-write): the
        # tick of S stays set, so a wait chosen from the cursor alone returns at once and the read busy-spins.
        svc = self._service()
        h = self._open(svc)
        buf = (ctypes.c_uint8 * MAX_EYE)()
        vmeta = _LPSCamFrameMeta()
        vmeta.struct_size = ctypes.sizeof(vmeta)
        self.assertEqual(self.dll.LPSCam_ReadStereoYuy2(h, buf, MAX_EYE, None, 0, ctypes.byref(vmeta), 0),
                         LPSCAM_OK)
        svc.publish_video()  # not read
        svc.vseq.value = svc.vseq.value + 1
        f = _new_kinect_frame()
        svc.publish_bodies([make_slot()])
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 500), LPSCAM_OK)
        svc.publish_bodies([make_slot()])  # not read
        svc.bseq.value = svc.bseq.value + 1

        for name, read in (
            ("video", lambda: self.dll.LPSCam_ReadStereoYuy2(h, buf, MAX_EYE, None, 0, ctypes.byref(vmeta), 600)),
            ("body", lambda: self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 600)),
        ):
            cpu0, wall0 = time.thread_time(), time.perf_counter()
            rc = read()
            cpu, wall = time.thread_time() - cpu0, time.perf_counter() - wall0
            self.assertEqual(rc, LPSCAM_ERR_NO_FRAME, name)
            self.assertGreater(wall, 0.5, name)
            self.assertLess(cpu, 0.15, f"{name}: {cpu:.3f} s of CPU in {wall:.3f} s")

        # The parked frame is then published: the reader picks it up at once.
        svc.vseq.value = svc.vseq.value + 1
        self.assertEqual(self.dll.LPSCam_ReadStereoYuy2(h, buf, MAX_EYE, None, 0, ctypes.byref(vmeta), 0),
                         LPSCAM_OK)
        self.assertEqual(vmeta.seq, svc.vseq.value)

    def test_close_wakes_a_blocked_read(self):
        svc = self._service()
        h = self._open(svc)
        f = _new_kinect_frame()
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 0), LPSCAM_ERR_NO_FRAME)
        res = {}

        def reader():
            res["rc"] = self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 5000)
            res["t1"] = time.perf_counter()

        t = threading.Thread(target=reader)
        t.start()
        time.sleep(0.05)
        t0 = time.perf_counter()
        self.dll.LPSCam_Close(h)
        t.join(3.0)
        self.assertEqual(res.get("rc"), LPSCAM_ERR_NO_FRAME)
        self.assertLess(res["t1"] - t0, 0.2)
        self.assertEqual(self.dll.LPSCam_ReadKinectBodies(h, ctypes.byref(f), 0), LPSCAM_ERR_INVALID_ARG)


@unittest.skipUnless(os.name == "nt", "PSCamera10.dll is Windows only")
class TestPSCamera10SyntheticService(unittest.TestCase):
    """The real LPSCamService.exe (synthetic frames, isolated namespace) through PSCamera10.dll."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.native_dir = _ensure_native_built()
        cls.dll = _load_dll(cls.native_dir / "PSCamera10.dll")

    def setUp(self) -> None:
        self.ns = f"ut_ps10s_{secrets.token_hex(4)}"
        env = dict(os.environ)
        env["LPSCAM_IPC_NAMESPACE"] = self.ns
        self.proc = subprocess.Popen(
            [str(self.native_dir / "LPSCamService.exe"), "--console", "--test-synthetic", "--test-synthetic-bodies=2"],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self._stop)
        self._env = mock.patch.dict(os.environ, {"LPSCAM_IPC_NAMESPACE": self.ns})
        self._env.start()
        self.addCleanup(self._env.stop)
        self.h = ctypes.c_void_p()
        deadline = time.monotonic() + 8.0
        rc = -2
        while time.monotonic() < deadline:
            rc = self.dll.LPSCam_Open(ctypes.byref(self.h), None)
            if rc == LPSCAM_OK:
                break
            time.sleep(0.05)
        self.assertEqual(rc, LPSCAM_OK)
        self.addCleanup(self.dll.LPSCam_Close, self.h)
        self.assertEqual(self.dll.LPSCam_EnableBodyTracking(self.h, 1), LPSCAM_OK)

    def _stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def _wait_tracked(self, mask_bits: int, timeout_s: float = 8.0) -> KinectFrame:
        f = _new_kinect_frame()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.dll.LPSCam_ReadKinectBodies(self.h, ctypes.byref(f), 200) == LPSCAM_OK and \
                    (f.tracked_mask & mask_bits) == mask_bits:
                return f
        self.fail(f"tracked_mask {mask_bits:#x} not reached")

    def test_matches_python_mapping_on_the_same_frame(self):
        self._wait_tracked(0b11)
        bf = _LPSCamBodyFrame()
        bf.struct_size = ctypes.sizeof(bf)
        f = _new_kinect_frame()
        for _ in range(200):
            self.assertEqual(self.dll.LPSCam_ReadBodyFrame(self.h, ctypes.byref(bf), 200), LPSCAM_OK)
            if self.dll.LPSCam_ReadKinectBodies(self.h, ctypes.byref(f), 0) == LPSCAM_OK and f.seq == bf.seq:
                break
        else:
            self.fail("could not read the same published frame through both calls")
        self.assertEqual(f.tracked_mask, bf.tracked_mask)
        ids = set()
        for i in range(4):
            if not (bf.tracked_mask >> i) & 1:
                self.assertEqual(f.bodies[i].is_tracked, 0)
                continue
            body = f.bodies[i]
            self.assertEqual(body.is_tracked, 1)
            self.assertEqual(body.tracking_id, bf.bodies[i].body_id)
            ids.add(body.tracking_id)
            ref = reference_kinect25(bf.bodies[i])
            for j in range(25):
                self.assertAlmostEqual(body.joints[j].x, ref[j][0], places=4)
                self.assertAlmostEqual(body.joints[j].y, ref[j][1], places=4)
                self.assertAlmostEqual(body.joints[j].z, ref[j][2], places=4)
                self.assertEqual(body.joints[j].tracking_state, expected_state(body.joints[j].confidence))
            self.assertEqual(body.joints[SPINE_MID].tracking_state, TRACKED)
        self.assertEqual(len(ids), 2)
        self.assertEqual(f.bodies[4].is_tracked + f.bodies[5].is_tracked, 0)

    def test_body_frame_carries_the_time_of_its_video_frame(self):
        # Games take speeds from this spacing: the inference time must not be in it. A body blended to the 30 Hz of a
        # Kinect carries the time of its step, up to one step before the frame; the publish time would be after it.
        self._wait_tracked(0b01)
        with mmap.mmap(-1, 64, tagname=f"Local\\LPSCamVideo_{self.ns}") as video:
            f, seen, prev = _new_kinect_frame(), 0, 0
            times: dict[int, int] = {}

            def note_video_time() -> None:
                seq, ts = struct.unpack_from("<QQ", video, 16)
                if not seq & 1 and struct.unpack_from("<Q", video, 16)[0] == seq:
                    times[seq] = ts

            deadline = time.monotonic() + 10.0
            while seen < 20 and time.monotonic() < deadline:
                note_video_time()
                if self.dll.LPSCam_ReadKinectBodies(self.h, ctypes.byref(f), 1) != LPSCAM_OK:
                    continue
                note_video_time()  # the body comes ~2 ms after its frame, often while the read above still waits
                self.assertGreater(f.timestamp_us - prev, 29_000)
                prev = f.timestamp_us
                if f.source_video_seq in times:
                    self.assertLessEqual(f.timestamp_us, times[f.source_video_seq])
                    self.assertLess(times[f.source_video_seq] - f.timestamp_us, 34_000)
                    seen += 1
        self.assertGreaterEqual(seen, 20)

    def test_frames_seen_well_under_a_timer_step_after_publish(self):
        self._wait_tracked(0b01)
        f = _new_kinect_frame()
        published: dict[int, int] = {}
        done = threading.Event()

        def watch() -> None:
            with mmap.mmap(-1, 64, tagname=f"Local\\LPSCamBody_{self.ns}") as body:
                while not done.is_set():
                    seq = struct.unpack_from("<Q", body, 16)[0]
                    if not seq & 1:
                        published.setdefault(seq, _qpc_us())
                    time.sleep(0)

        interval = sys.getswitchinterval()
        sys.setswitchinterval(0.0002)
        watcher = threading.Thread(target=watch, daemon=True)
        watcher.start()
        reads = []
        try:
            for _ in range(40):
                if self.dll.LPSCam_ReadKinectBodies(self.h, ctypes.byref(f), 200) == LPSCAM_OK:
                    reads.append((f.seq, _qpc_us()))
        finally:
            done.set()
            watcher.join(2)
            sys.setswitchinterval(interval)
        lat_ms = [(t - published[s]) / 1000.0 for s, t in reads[1:] if s in published]
        self.assertGreater(len(lat_ms), 20)
        # Sleep-step polling gave ~8 ms median
        self.assertLess(statistics.median(lat_ms), 5.0, lat_ms)

    def test_v2_calls_still_work(self):
        self._wait_tracked(0b01)
        bf = _LPSCamBodyFrame()
        bf.struct_size = ctypes.sizeof(bf)  # the API v2 struct, unchanged
        self.assertEqual(self.dll.LPSCam_ReadBodyFrame(self.h, ctypes.byref(bf), 500), LPSCAM_OK)
        self.assertTrue(bf.tracked_mask & 1)
        self.assertGreater(bf.bodies[0].landmarks[0].visibility, 0.5)
        mask = (ctypes.c_uint8 * (320 * 240))()
        meta = _LPSCamMaskMeta()
        meta.struct_size = ctypes.sizeof(meta)
        self.assertEqual(self.dll.LPSCam_ReadSilhouetteMask(self.h, mask, len(mask), ctypes.byref(meta), 500),
                         LPSCAM_OK)
        self.assertLessEqual(max(bytes(mask)), 4)
        buf = (ctypes.c_uint8 * MAX_EYE)()
        vmeta = _LPSCamFrameMeta()
        vmeta.struct_size = ctypes.sizeof(vmeta)
        self.assertEqual(self.dll.LPSCam_ReadStereoYuy2(self.h, buf, MAX_EYE, None, 0, ctypes.byref(vmeta), 500),
                         LPSCAM_OK)
        self.assertGreater(vmeta.width, 0)


if __name__ == "__main__":
    unittest.main()
