"""
Room points of the 3D view: what the two lenses measure, as dots around the skeleton. Coloured by distance only, so the
Body Tracking page still never shows the camera image.

The room memory comes from Skalitz Studio (Legacy PSCam Sensor, tools/skalitz_studio.py).
"""
from __future__ import annotations

from typing import NamedTuple, Optional

import cv2
import numpy as np

from ui.stereo_view import FAR_M, NEAR_M, compute_depth

MATCH_W = 640                    # four times less depth noise than the 320 grid of the Depth view
CLOUD_W, CLOUD_H = 320, 200      # one dot for each 2 x 2 matched pixels
FOCAL_1280 = 815.0


def _bgra(b: np.ndarray) -> np.ndarray:
    """N x 3 colours as N x uint32, the way they lie in a BGRA picture."""
    return cv2.cvtColor(b.astype(np.uint8)[None], cv2.COLOR_BGR2BGRA).view(np.uint32).reshape(-1)


PERSON_BGRA = _bgra(np.array([(222, 216, 208)]))
_LEVELS = np.linspace(0.0, 1.0, 256)[:, None]
ROOM_BGRA = _bgra((1.0 - _LEVELS) * (196, 178, 160) + _LEVELS * (92, 78, 68))   # near to far


class RoomPoints(NamedTuple):
    """N x 3 metres in Kinect camera space (+X = left of the raw picture, +Y up, +Z away)."""

    room: np.ndarray
    room_bgra: np.ndarray
    person: np.ndarray


def _reduce(depth_m: np.ndarray) -> np.ndarray:
    """Mean of the known distances of each 2 x 2 block; 0 with fewer than three."""
    size = (CLOUD_W, CLOUD_H)
    share = cv2.resize((depth_m > 0.0).astype(np.float32), size, interpolation=cv2.INTER_AREA)
    total = cv2.resize(depth_m, size, interpolation=cv2.INTER_AREA)
    return np.where(share > 0.7, total / np.maximum(share, 0.7), 0.0).astype(np.float32)


def _drop_flying(z: np.ndarray) -> np.ndarray:
    """An edge gets distances between the near thing and the wall behind it, which would hang as streaks between both."""
    k = np.ones((3, 3), np.uint8)
    far = cv2.dilate(z, k)
    near = cv2.erode(np.where(z > 0.0, z, 99.0).astype(np.float32), k)
    return np.where((z > 0.0) & (far - near <= 0.05 + 0.08 * z), z, 0.0).astype(np.float32)


class RoomCloud:
    """
    Turns pairs of pictures into points. A room pixel appears after MIN_HITS readings that agree (single readings
    flicker) and is averaged from then on. It stays while a player stands in front of it, goes when something else is
    measured there, and fades out in about 25 s when nothing is. Players are drawn live and never learned.
    """

    MIN_HITS = 4
    MAX_HITS = 30
    FORGET_EVERY = 4

    def __init__(self) -> None:
        self._z = np.zeros((CLOUD_H, CLOUD_W), np.float32)
        self._hits = np.zeros((CLOUD_H, CLOUD_W), np.int16)
        self._n = 0
        k = 1280.0 / FOCAL_1280
        x = (0.5 - (np.arange(CLOUD_W, dtype=np.float32) + 0.5) / CLOUD_W) * k
        y = (0.5 - (np.arange(CLOUD_H, dtype=np.float32) + 0.5) / CLOUD_H) * k * CLOUD_H / CLOUD_W
        rays = np.stack((*np.meshgrid(x, y), np.ones((CLOUD_H, CLOUD_W))), axis=2)
        self._rays = rays.reshape(-1, 3).astype(np.float32)

    def update(self, right_bgr: np.ndarray, left_bgr: np.ndarray, v_offset_px: float,
               player_mask: Optional[np.ndarray]) -> RoomPoints:
        z = _drop_flying(_reduce(compute_depth(right_bgr, left_bgr, v_offset_px, width=MATCH_W)))
        z[(z < NEAR_M) | (z > FAR_M)] = 0.0
        return self.add(z, player_mask)

    def add(self, z: np.ndarray, player_mask: Optional[np.ndarray]) -> RoomPoints:
        """`z`: CLOUD_H x CLOUD_W metres (0 = unknown); `player_mask`: silhouettes of LPSCamService (0 = room, slot + 1)."""
        player = np.zeros(z.shape, np.uint8)
        around = player > 0
        if player_mask is not None and player_mask.any():
            player = cv2.resize(player_mask, (CLOUD_W, CLOUD_H), interpolation=cv2.INTER_NEAREST)
            around = cv2.dilate(player, np.ones((13, 13), np.uint8)) > 0   # hair, clothes, and a mask one frame late
        self._learn(z, around)
        room = self._hits >= self.MIN_HITS
        level = np.clip((self._z[room] - NEAR_M) * (255.0 / (FAR_M - NEAR_M)), 0.0, 255.0).astype(np.uint8)
        return RoomPoints(
            self._points(self._z, room),
            ROOM_BGRA[level],
            self._points(z, self._on_player(z, player)),
        )

    def _learn(self, z: np.ndarray, around_player: np.ndarray) -> None:
        self._n += 1
        seen = (z > 0.0) & ~around_player
        known = self._hits > 0
        # Stereo error grows with the square of the distance: 6 cm at 1.5 m, 20 cm at 3 m
        agree = seen & known & (np.abs(z - self._z) <= 0.02 + 0.02 * z * z)
        rate = np.maximum(0.08, 1.0 / (self._hits[agree].astype(np.float32) + 1.0))
        self._z[agree] += rate * (z[agree] - self._z[agree])
        self._hits[agree] = np.minimum(self._hits[agree] + 1, self.MAX_HITS)
        self._hits[seen & known & ~agree] -= 2
        if self._n % self.FORGET_EVERY == 0:
            self._hits[known & ~seen & ~around_player] -= 1
        np.maximum(self._hits, 0, out=self._hits)
        new = seen & (self._hits == 0)
        self._z[new] = z[new]
        self._hits[new] = 1

    @staticmethod
    def _on_player(z: np.ndarray, player: np.ndarray) -> np.ndarray:
        """Pixels inside the silhouette, without the wall that shows between an arm and the body."""
        on = (player > 0) & (z > 0.0)
        for value in np.unique(player[on]):   # one distance for each player, also when two of them touch
            part = on & (player == value)
            on &= ~part | (np.abs(z - float(np.median(z[part]))) <= 0.8)
        return on

    def _points(self, z: np.ndarray, use: np.ndarray) -> np.ndarray:
        at = np.flatnonzero(use)
        return self._rays[at] * z.reshape(-1)[at, None]


__all__ = ["CLOUD_H", "CLOUD_W", "PERSON_BGRA", "RoomCloud", "RoomPoints"]
