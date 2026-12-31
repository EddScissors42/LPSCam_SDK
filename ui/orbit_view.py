"""
3D skeleton view of the Body Tracking page: the 25 Kinect v2 joints a game reads (LPSCam_ReadKinectBodies), seen from
any side. The front picture hides depth errors; from the side a leaning torso or an arm flying forward is obvious.

`OrbitView` comes from Skalitz Studio (Legacy PSCam Sensor, tools/skalitz_studio.py).
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import cv2
import numpy as np

from ui.kinect_look import BONE_INFERRED_BGR, BONE_TRACKED_BGR, JOINT_TRACKED_BGR, KINECT_BONES
from ui.room_cloud import PERSON_BGRA, RoomPoints

STATE_NOT_TRACKED, STATE_INFERRED, STATE_TRACKED = 0, 1, 2
AXIS_JOINTS = (4, 8, 6, 10, 7, 11)  # shoulders, wrists, hands
AXIS_COLORS_BGR = ((70, 70, 235), (90, 200, 70), (240, 140, 60))  # X red, Y green (along the bone), Z blue
AXIS_LENGTH_M = 0.13
BACKGROUND_BGR = (40, 36, 34)
GRID_BGR = (74, 68, 64)
CAMERA_BGR = (230, 200, 120)
TEXT_BGR = (214, 208, 202)
FEET = (14, 15, 18, 19)

PRESETS = {"front": (0.0, 0.10), "side": (math.pi / 2.0, 0.10), "top": (0.0, 1.45)}


class OrbitView:
    """Virtual camera orbiting a target point; yaw/pitch in radians, `dist` in metres."""

    HOME_DIST = 3.4

    def __init__(self):
        self.target = np.array((0.0, -0.1, 2.5), np.float64)
        self.reset()

    def reset(self) -> None:
        self.set_preset("front")
        self.dist = self.HOME_DIST

    def set_preset(self, name: str) -> None:
        self.yaw, self.pitch = PRESETS[name]

    def rotation(self) -> np.ndarray:
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
        rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, sp], [0.0, -sp, cp]])
        return rx @ ry

    def project(self, pts: np.ndarray, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        """(N x 2 pixels, N view depths) of N x 3 points; depth <= 0.05 means behind the virtual camera."""
        pts = np.asarray(pts).reshape(-1, 3)
        kind = np.float32 if pts.dtype == np.float32 else np.float64   # room points are many, and good to a centimetre
        q = (pts - self.target.astype(kind)) @ self.rotation().T.astype(kind)
        depth = q[:, 2] + self.dist
        f = 1.25 * h
        safe = np.where(depth > 0.05, depth, 1.0)
        return np.stack((w * 0.5 + f * q[:, 0] / safe, h * 0.5 - f * q[:, 1] / safe), axis=1), depth

    def orbit(self, dx: float, dy: float) -> None:
        """The near side of the body follows the mouse."""
        self.yaw = (self.yaw - dx * 0.008 + math.pi) % (2.0 * math.pi) - math.pi
        self.pitch = float(np.clip(self.pitch + dy * 0.008, -1.45, 1.45))

    def zoom(self, steps: float) -> None:
        self.dist = float(np.clip(self.dist * (0.88 ** steps), 0.8, 9.0))


def quat_axes(q: Sequence[float]) -> np.ndarray:
    """3 x 3 matrix whose rows are the X, Y and Z axes of a unit quaternion (x, y, z, w)."""
    x, y, z, w = (float(v) for v in q)
    return np.array((
        (1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)),
        (2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w)),
        (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)),
    ))


class SkeletonScene:
    """Draws the tracked bodies with a floor grid at their feet and the camera at the origin."""

    def __init__(self):
        self.view = OrbitView()
        self._floor_y: Optional[float] = None
        self._grid_y = -1.0
        self._centred = self._gliding = False
        self._blank: Optional[np.ndarray] = None
        self._room: Optional[tuple] = None   # (what it was drawn for, picture)

    def reset(self) -> None:
        self.view.reset()
        self._centred = False

    def set_preset(self, name: str) -> None:
        self.view.set_preset(name)
        self._centred = False

    def _follow(self, bodies: Sequence[dict], *, still: bool) -> None:
        """
        Keeps the bodies in the middle and the grid under the lowest foot, both slowly. `still`: the room is in view, so
        it moves only when the bodies are 0.6 m off the middle, and the grid only when it is clearly wrong.
        """
        centre = np.mean([b["joints"][0] for b in bodies], axis=0)  # hips: feet and raised hands both fit
        feet = min(float(b["joints"][list(FEET), 1].min()) for b in bodies)
        if not (np.isfinite(centre).all() and math.isfinite(feet)):
            return
        if not self._centred or self._floor_y is None:
            self.view.target[:] = centre
            self._floor_y = feet
            self._centred = True
        else:
            away = float(np.linalg.norm(centre - self.view.target))
            self._gliding = still and away > (0.1 if self._gliding else 0.6)
            if self._gliding or not still:
                self.view.target += (0.08 if still else 0.03) * (centre - self.view.target)
            self._floor_y += (0.2 if feet < self._floor_y else 0.01) * (feet - self._floor_y)
        if not still or abs(self._floor_y - self._grid_y) > 0.04:
            self._grid_y = self._floor_y

    def render(self, bodies: Sequence[dict], *, width: int = 960, height: int = 600, axes: bool = False,
               mirror: bool = True, cloud: Optional[RoomPoints] = None) -> np.ndarray:
        if self._blank is None or self._blank.shape[:2] != (height, width):
            self._blank = np.full((height, width, 3), BACKGROUND_BGR, np.uint8)
        img = self._blank.copy()
        if bodies:
            self._follow(bodies, still=cloud is not None)
        # Kinect +X is the left of the raw picture, so drawing it to the right already gives the mirrored view
        flip = np.array((1.0 if mirror else -1.0, 1.0, 1.0), np.float32)
        keep = self.view.target.copy()
        self.view.target *= flip
        try:
            if cloud is None:
                self._draw_room(img, flip)
            else:
                img = self._room_picture(img, flip, cloud)
            for body in sorted(bodies, key=lambda b: -float(b["joints"][1][2])):
                self._draw_body(img, body, flip, axes, label=len(bodies) > 1)
        finally:
            self.view.target[:] = keep
        return img

    def _segments(self, img: np.ndarray, a: np.ndarray, b: np.ndarray, colors: Sequence, thick: int = 1) -> None:
        """Lines a[i] -> b[i]; `colors` is cycled."""
        h, w = img.shape[:2]
        px, depth = self.view.project(np.concatenate((a, b)), w, h)
        ok = (depth > 0.15) & (np.abs(px) < 20000).all(axis=1)
        n = len(a)
        pts = np.where(ok[:, None], px, 0.0).astype(int).tolist()
        for i in range(n):
            if ok[i] and ok[n + i]:
                cv2.line(img, pts[i], pts[n + i], colors[i % len(colors)], thick, cv2.LINE_AA)

    def _room_picture(self, blank: np.ndarray, flip: np.ndarray, cloud: RoomPoints) -> np.ndarray:
        """Grid and dots. New points come a few times per second and the skeleton 30 times, so the picture is kept."""
        v = self.view
        drawn_for = (id(cloud), blank.shape, v.yaw, v.pitch, v.dist, *v.target.tolist(), self._grid_y)
        if self._room is None or self._room[0] != drawn_for:
            self._draw_room(blank, flip)
            bgra = cv2.cvtColor(blank, cv2.COLOR_BGR2BGRA)
            self._draw_points(bgra, cloud.room * flip, cloud.room_bgra)
            self._draw_points(bgra, cloud.person * flip, PERSON_BGRA)   # last: from the side a wall would hide them
            self._room = (drawn_for, cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR), cloud)   # `cloud` kept: its id stays unique
        return self._room[1].copy()

    def _draw_points(self, img: np.ndarray, pts: np.ndarray, colors: np.ndarray) -> None:
        """Dots of 2 x 2 pixels, far to near, on a BGRA picture. `colors`: BGRA as uint32, one for each point or one."""
        h, w = img.shape[:2]
        px, depth = self.view.project(pts, w, h)
        ok = np.flatnonzero((depth > 0.15) & (px[:, 0] >= 0) & (px[:, 0] < w - 1) & (px[:, 1] >= 0) & (px[:, 1] < h - 1))
        # Whole centimetres in 16 bits: numpy sorts those many times faster than floats
        order = ok[np.argsort((-100.0 * np.minimum(depth[ok], 300.0)).astype(np.int16), kind="stable")]
        at = px[order, 1].astype(np.int32) * w + px[order, 0].astype(np.int32)
        # All four pixels of a dot before the next dot: a far one must not write over a near one
        four = (at[:, None] + np.array((0, 1, w, w + 1), np.int32)).reshape(-1)
        img.view(np.uint32).reshape(-1)[four] = np.repeat(colors[order], 4) if len(colors) > 1 else colors

    def _draw_room(self, img: np.ndarray, flip: np.ndarray) -> None:
        y = self._grid_y
        xs, zs = np.arange(-2.0, 2.01, 0.5), np.arange(0.0, 4.51, 0.5)
        a = [(x, y, zs[0]) for x in xs] + [(xs[0], y, z) for z in zs]
        b = [(x, y, zs[-1]) for x in xs] + [(xs[-1], y, z) for z in zs]
        self._segments(img, np.array(a), np.array(b), (GRID_BGR,))
        # The camera and its forward direction
        c = np.array([(-0.14, -0.03, 0.0), (0.14, -0.03, 0.0), (0.14, 0.03, 0.0), (-0.14, 0.03, 0.0)])
        h, w = img.shape[:2]
        if self.view.project(np.zeros((1, 3)), w, h)[1][0] < 1.5:
            c = c[:0]  # seen from behind the camera it would cover the body
        self._segments(img, c, np.roll(c, -1, axis=0), (CAMERA_BGR,), 2)
        if len(c):
            self._segments(img, np.zeros((1, 3)), np.array([[0.0, 0.0, 0.35]]), (CAMERA_BGR,), 2)
        for text, pt in (*((("Camera", (0.0, 0.10, 0.0)),) if len(c) else ()), *((f"{m} m", (2.12 * flip[0], y, float(m))) for m in (1, 2, 3, 4))):
            p, z = self.view.project(np.array([pt]) * flip, w, h)
            if z[0] > 0.3 and 0 <= p[0][0] < w and 0 <= p[0][1] < h:
                cv2.putText(img, text, (int(p[0][0]) - 14, int(p[0][1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5, TEXT_BGR, 1, cv2.LINE_AA)

    def _draw_body(self, img: np.ndarray, body: dict, flip: np.ndarray, axes: bool, *, label: bool) -> None:
        h, w = img.shape[:2]
        joints = np.asarray(body["joints"], np.float64)
        state = np.asarray(body["tracking_state"])
        shown = (state != STATE_NOT_TRACKED) & np.isfinite(joints).all(axis=1)
        pts, depth = self.view.project(np.where(shown[:, None], joints, 0.0) * flip, w, h)
        shown &= (depth > 0.15) & (np.abs(pts) < 20000).all(axis=1)
        px = [(int(x), int(y)) if ok else (0, 0) for (x, y), ok in zip(pts, shown, strict=True)]
        thick = max(2, round(h / 200))
        # Far bones first, so an arm in front of the body covers it
        for a, b in sorted(KINECT_BONES, key=lambda ab: -(depth[ab[0]] + depth[ab[1]])):
            if shown[a] and shown[b]:
                tracked = state[a] == STATE_TRACKED and state[b] == STATE_TRACKED
                cv2.line(img, px[a], px[b], BONE_TRACKED_BGR if tracked else BONE_INFERRED_BGR, thick, cv2.LINE_AA)
        for j in np.argsort(-depth):
            if shown[j]:
                half = max(2, round(h / 170))
                color = JOINT_TRACKED_BGR if state[j] == STATE_TRACKED else BONE_INFERRED_BGR
                cv2.rectangle(img, (px[j][0] - half, px[j][1] - half), (px[j][0] + half, px[j][1] + half), color, -1)
        if axes:
            use = [j for j in AXIS_JOINTS if shown[j]]
            if use:
                starts = np.repeat(joints[use], 3, axis=0)
                ends = starts + np.concatenate([quat_axes(body["orientations"][j]) for j in use]) * AXIS_LENGTH_M
                self._segments(img, starts * flip, ends * flip, AXIS_COLORS_BGR, thick)
        if label and shown[3]:
            cv2.putText(img, f"P{int(body['slot']) + 1}", (px[3][0] - 12, px[3][1] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        TEXT_BGR, 2, cv2.LINE_AA)


__all__ = ["OrbitView", "PRESETS", "SkeletonScene", "quat_axes"]
