"""
Depth view of Camera Preview: a colour map of how far things are, from the two lenses, to check that both sensors are
aligned, clean and working. It is a picture for people; LPSCamService measures the body with its own matcher.
On this small grid the distance is good to about 5% at 3.5 m.

Plain walls have nothing to match and stay empty, and a mirror shows the distance of the reflected room.
"""
from __future__ import annotations

import math
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

STEREO_FB_1280 = 815.0 * 0.0804  # focal length (px) x lens distance (m) of the PS4 Camera, as in stereo_matcher.hpp
GRID_W, GRID_H = 320, 200
MAX_DISPARITY = 32               # at GRID_W: nearest distance about 0.55 m
NEAR_M, FAR_M = 0.6, 5.0
MAX_VERTICAL_OFFSET_PX = 4.0     # at 1280x800; the tracker follows a constant offset up to 12 px
MAX_BRIGHTNESS_DIFF = 0.15
MIN_DISPARITY = 2.5              # at GRID_W: beyond about 6.5 m the answer is mostly noise
EMPTY_BGR = (30, 26, 23)

_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 5))
_FLOW = {"winSize": (21, 21), "maxLevel": 3}


def _grey(bgr: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def vertical_offset_px(right_bgr: np.ndarray, left_bgr: np.ndarray) -> Optional[float]:
    """Median height difference (v_left - v_right) of the same points in both lenses, in 1280x800 pixels."""
    r, l = _grey(right_bgr, 640, 400), _grey(left_bgr, 640, 400)
    pts = cv2.goodFeaturesToTrack(r, 200, 0.02, 12)
    if pts is None or len(pts) < 12:
        return None
    moved, ok, _err = cv2.calcOpticalFlowPyrLK(r, l, pts, None, **_FLOW)
    back, ok2, _err = cv2.calcOpticalFlowPyrLK(l, r, moved, None, **_FLOW)
    delta = (moved - pts).reshape(-1, 2)
    good = (
        (ok.ravel() == 1) & (ok2.ravel() == 1)
        & (np.abs(back - pts).reshape(-1, 2).max(axis=1) < 0.5)
        & (delta[:, 0] < 1.0)  # the left lens sees everything further left
        & (np.abs(delta[:, 1]) < 16.0)
    )
    return float(np.median(delta[good, 1]) * 2.0) if int(good.sum()) >= 12 else None


def brightness_difference(right_bgr: np.ndarray, left_bgr: np.ndarray) -> float:
    """Relative brightness of the left lens against the right one (-0.2 = 20% darker)."""
    r, l = float(right_bgr[::8, ::8].mean()), float(left_bgr[::8, ::8].mean())
    return (l - r) / max(1.0, r)


def compute_depth(right_bgr: np.ndarray, left_bgr: np.ndarray, v_offset_px: float = 0.0, *,
                  width: int = GRID_W) -> np.ndarray:
    """
    Distance in metres on a grid of the right lens picture (0 = unknown), GRID_W x GRID_H unless `width` (a multiple of
    GRID_W) asks for a finer one.
    """
    fine = width // GRID_W
    height, max_disparity, min_disparity = GRID_H * fine, MAX_DISPARITY * fine, MIN_DISPARITY * fine
    r = _CLAHE.apply(_grey(right_bgr, width, height))
    l = _CLAHE.apply(_grey(left_bgr, width, height))
    if abs(v_offset_px) > 0.2:
        shift = np.float32([[1, 0, 0], [0, 1, v_offset_px * height / 800.0]])
        l = cv2.warpAffine(l, shift, (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                           borderMode=cv2.BORDER_REPLICATE)
    # Extra columns on the left: the matcher cannot answer for the first MAX_DISPARITY ones
    r, l = (cv2.copyMakeBorder(g, 0, 0, max_disparity, 0, cv2.BORDER_CONSTANT) for g in (r, l))
    sgbm = cv2.StereoSGBM_create(0, max_disparity, 5, 200, 800, uniquenessRatio=8, speckleWindowSize=60, speckleRange=2,
                                 mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = sgbm.compute(r, l)[:, max_disparity:].astype(np.float32) / 16.0
    fb = STEREO_FB_1280 * width / 1280.0
    return np.where(disp >= min_disparity, fb / np.maximum(disp, min_disparity), 0.0).astype(np.float32)


def colorize_depth(depth_m: np.ndarray, width: int = 960, height: int = 600) -> np.ndarray:
    """Near = red, far = blue, unknown = dark. Logarithmic, to tell 2 m from 3 m."""
    known = depth_m > 0.0
    level = np.log(FAR_M / np.clip(np.where(known, depth_m, FAR_M), NEAR_M, FAR_M)) / math.log(FAR_M / NEAR_M)
    img = cv2.applyColorMap((20.0 + 220.0 * level).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[~known] = EMPTY_BGR
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_NEAREST)


def draw_depth_legend(img: np.ndarray) -> None:
    """Distance scale at the bottom right, drawn after mirror and rotation so it stays readable."""
    h, w = img.shape[:2]
    marks = (0.6, 1.0, 1.5, 2.0, 3.0, 5.0)
    bw, bh = 340, 16
    x0, y0 = w - bw - 26, h - 52
    if x0 < 0 or y0 < 0:
        return
    cv2.rectangle(img, (x0 - 12, y0 - 10), (w - 10, h - 8), (23, 16, 13), -1)
    ramp = np.geomspace(NEAR_M, FAR_M, bw, dtype=np.float32)[None, :]
    img[y0:y0 + bh, x0:x0 + bw] = colorize_depth(ramp, bw, bh)
    for m in marks:
        x = x0 + int(math.log(m / NEAR_M) / math.log(FAR_M / NEAR_M) * (bw - 1))
        text = f"{m:g}" + (" m" if m == marks[-1] else "")
        tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)[0][0]
        cv2.putText(img, text, (min(max(x - tw // 2, x0 - 6), w - tw - 12), y0 + bh + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                    (236, 232, 226), 1, cv2.LINE_AA)


def lens_verdict(v_offset: Optional[float], brightness: float, coverage: float) -> tuple[str, str]:
    """(pill tone, short text) about the pair of lenses."""
    if abs(brightness) > MAX_BRIGHTNESS_DIFF:
        darker = "Left" if brightness < 0 else "Right"
        return "warn", f"{darker} lens is darker: clean or uncover it"
    if v_offset is not None and abs(v_offset) > MAX_VERTICAL_OFFSET_PX:
        return "warn", f"Lenses {abs(v_offset):.1f} px out of line"
    if v_offset is None or coverage < 0.10:
        return "warn", "Too little detail to compare the lenses"
    return "ok", f"Lenses match ({abs(v_offset):.1f} px)"


def depth_view(right_bgr: np.ndarray, left_bgr: np.ndarray, v_offset: Optional[float]) -> dict:
    """What the Depth view of Camera Preview shows."""
    depth = compute_depth(right_bgr, left_bgr, v_offset or 0.0)
    return {
        "depth_m": depth,
        "coverage": float((depth > 0.0).mean()),
        "v_offset_px": v_offset,
        "brightness": brightness_difference(right_bgr, left_bgr),
    }


class StereoDepthWorker:
    """Reads both lenses and runs `compute` on them about `rate_hz` times per second, off the UI thread."""

    def __init__(self, read_stereo: Callable[[], object], rate_hz: float = 10.0,
                 compute: Callable[[np.ndarray, np.ndarray, Optional[float]], object] = depth_view):
        self._read = read_stereo
        self._compute = compute
        self._period = 1.0 / rate_hz
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest: Optional[object] = None
        self._thread = threading.Thread(target=self._run, name="LPSCamDepthView", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        v_offset: Optional[float] = None
        next_offset = 0.0
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                pair = self._read()
                if pair is not None and not self._stop.is_set():
                    # LPSCamService gives (left, right), the direct WinUSB backend a dict
                    left, right = (pair["left_bgr"], pair["right_bgr"]) if isinstance(pair, dict) else pair
                    if t0 >= next_offset:
                        new = vertical_offset_px(right, left)
                        if new is not None:
                            v_offset = new if v_offset is None else 0.7 * v_offset + 0.3 * new
                        next_offset = t0 + 1.0
                    result = self._compute(right, left, v_offset)
                    with self._lock:
                        self._latest = result
            except Exception:
                pass  # a frame lost while the camera closes; the next one starts clean
            self._stop.wait(max(0.005, self._period - (time.monotonic() - t0)))

    def take(self) -> Optional[object]:
        """The newest result, once."""
        with self._lock:
            result, self._latest = self._latest, None
        return result

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=0.5)


__all__ = [
    "StereoDepthWorker",
    "brightness_difference",
    "colorize_depth",
    "compute_depth",
    "depth_view",
    "draw_depth_legend",
    "lens_verdict",
    "vertical_offset_px",
]
