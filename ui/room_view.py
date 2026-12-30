"""
Where to stand: position advice from the tracked bodies (pure) and the top-down room map of the Room Setup page.

Geometry of the PS4 Camera at 1280x800 (focal length 815 px): at a distance Z it sees 1.57 x Z wide and 0.98 x Z high.
A dancer needs about 2.2 m of height with the arms up and 1.7 m of width with the arms open, hence the zones below.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Optional, Sequence

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QFrame, QSizePolicy

from lpscam_sdk.diagnostics import MIN_LUMA_OK

FOCAL_PX, IMAGE_W, IMAGE_H = 815.0, 1280.0, 800.0
HALF_WIDTH_PER_M = 0.5 * IMAGE_W / FOCAL_PX
HALF_FOV_DEG = math.degrees(math.atan(HALF_WIDTH_PER_M))

TOO_CLOSE_M = 1.8
IDEAL_MIN_M = 2.2
IDEAL_MAX_M = 3.6
ARM_REACH_M = 0.85            # body centre to fingertips, arm open
NOSE_TO_RAISED_HAND_M = 0.52  # room needed above the nose for raised arms
MIN_ANKLE_CONF = 0.30         # LPSCAM_KINECT_TRACKED_MIN_CONF: below it the service guesses the legs
_NOSE, _ANKLES = 0, (27, 28)

# (fill, edge) per slot, the colours of the Body Tracking page
SLOT_COLORS = (("#1260B9", "#56CEFF"), ("#E6782E", "#FFBC60"), ("#3AB95F", "#73F596"), ("#CD4EBE", "#FF96F5"))


@dataclass(frozen=True)
class Advice:
    key: str
    tone: str  # StatusPill tone
    text: str


GOOD = Advice("good", "ok", "Good spot. Arms and legs fit in the picture.")
NOBODY = Advice("nobody", "neutral", "Stand where you will dance.")
LOW_LIGHT = Advice("low_light", "warn", "The room is dark. Turn on a light.")
_ORDER = ("too_close", "too_far", "legs", "side", "arms", "tight")


def body_advice(body: dict) -> Advice:
    """The most important thing to fix for one body of read_body_frame()."""
    z = float(body.get("depth_m") or 0.0)
    x = float(body.get("center_x_m") or 0.0)
    if not math.isfinite(z) or z <= 0.0:
        return NOBODY
    if z < TOO_CLOSE_M:
        return Advice("too_close", "err", f"Too close. Step back about {IDEAL_MIN_M - z:.1f} m.")
    if z > IDEAL_MAX_M:
        return Advice("too_far", "warn", f"Too far. Come about {max(0.1, z - IDEAL_MAX_M):.1f} m closer.")
    lm = body.get("landmarks")
    if lm is not None and len(lm) >= 33:
        if any(float(lm[i][3]) < MIN_ANKLE_CONF or float(lm[i][1]) > 0.985 for i in _ANKLES):
            return Advice("legs", "warn", "Your feet are out of the picture. Step back or tilt the camera down.")
    if abs(x) + ARM_REACH_M > HALF_WIDTH_PER_M * z:
        # The picture is not mirrored: a dancer on its right side is standing to their own left
        return Advice("side", "warn", f"Too far to one side. Move to your {'right' if x > 0 else 'left'}.")
    if lm is not None and len(lm) >= 33:
        if float(lm[_NOSE][1]) < NOSE_TO_RAISED_HAND_M * FOCAL_PX / IMAGE_H / z:
            return Advice("arms", "warn", "Raised arms leave the picture. Step back or tilt the camera up.")
    if z < IDEAL_MIN_M:
        return Advice("tight", "warn", "A bit close. Step back a little if you can.")
    return GOOD


def room_advice(bodies: Sequence[dict], luma: Optional[float] = None) -> Advice:
    """One advice for the whole room: the worst body first, then the light."""
    worst: Optional[tuple[int, dict, Advice]] = None
    for body in bodies:
        adv = body_advice(body)
        if adv.key in _ORDER and (worst is None or _ORDER.index(adv.key) < worst[0]):
            worst = (_ORDER.index(adv.key), body, adv)
    if worst is not None:
        _rank, body, adv = worst
        if len(bodies) > 1:
            return Advice(f"{adv.key}:{body.get('slot', 0)}", adv.tone, f"P{int(body.get('slot', 0)) + 1}: {adv.text}")
        return adv
    if luma is not None and luma < MIN_LUMA_OK:
        return LOW_LIGHT
    return GOOD if bodies else NOBODY


class AdviceHold:
    """Changes the advice only after the new one lasted `hold_s`, so the text does not flicker."""

    def __init__(self, hold_s: float = 0.5):
        self.hold_s = float(hold_s)
        self.current = NOBODY
        self._candidate = NOBODY.key
        self._since = 0.0

    def update(self, advice: Advice, now: float) -> Advice:
        if advice.key == self.current.key:
            self.current = advice  # same problem, fresh numbers
            self._candidate = advice.key
        elif advice.key != self._candidate:
            self._candidate, self._since = advice.key, now
        elif now - self._since >= self.hold_s:
            self.current = advice
        return self.current


class RoomMapWidget(QFrame):
    """Top-down map as the dancer sees it: the camera is at the top and left is the dancer's left."""

    RANGE_M = 4.5
    TRAIL_S = 2.0

    def __init__(self, font_heading: str = "", parent=None):
        super().__init__(parent)
        self._font = font_heading or "Segoe UI"
        self._bodies: list[dict] = []
        self._trails: dict[int, deque] = {}
        self._title = ""
        self._subtitle = ""
        self.setMinimumHeight(220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_bodies(self, bodies: Sequence[dict], now: float) -> None:
        self._title = ""
        self._bodies = [dict(b) for b in bodies]
        for b in self._bodies:
            self._trails.setdefault(int(b.get("slot", 0)), deque(maxlen=90)).append(
                (now, float(b.get("center_x_m") or 0.0), float(b.get("depth_m") or 0.0)))
        for slot in list(self._trails):
            trail = self._trails[slot]
            while trail and now - trail[0][0] > self.TRAIL_S:
                trail.popleft()
            if not trail:
                del self._trails[slot]
        self.update()

    def set_message(self, title: str, subtitle: str = "") -> None:
        self._title, self._subtitle = title, subtitle
        self._bodies = []
        self._trails.clear()
        self.update()

    def _scale(self) -> float:
        return (self.height() - 46.0) / self.RANGE_M

    def to_screen(self, x_m: float, z_m: float) -> QPointF:
        """Camera space (picture not mirrored) to widget pixels (mirrored, like looking at the TV)."""
        s = self._scale()
        return QPointF(self.width() * 0.5 - x_m * s, 26.0 + z_m * s)

    def _band(self, z0: float, z1: float, margin: float) -> QPolygonF:
        half = [max(0.0, HALF_WIDTH_PER_M * z - margin) for z in (z0, z1)]
        return QPolygonF([self.to_screen(-half[0], z0), self.to_screen(half[0], z0),
                          self.to_screen(half[1], z1), self.to_screen(-half[1], z1)])

    def _text(self, p: QPainter, x: float, y: float, text: str, color: str, size: int = 10, bold: bool = False,
              width: float = 120.0) -> None:
        font = QFont(self._font)
        font.setPixelSize(size)
        font.setBold(bold)
        p.setFont(font)
        p.setPen(QColor(color))
        p.drawText(QRectF(x - width / 2, y - size, width, size * 2.0), Qt.AlignmentFlag.AlignCenter, text)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 13, 13)
        p.setClipPath(clip)
        p.fillRect(rect, QColor("#0D1017"))
        if self._title:
            self._text(p, rect.center().x(), rect.center().y() - 12, self._title, "#E2E8F0", 15, True, rect.width() - 40)
            font = QFont(p.font())
            font.setPixelSize(12)
            font.setBold(False)
            p.setFont(font)
            p.setPen(QColor("#94A3B8"))
            p.drawText(QRectF(rect.left() + 20, rect.center().y() + 4, rect.width() - 40, 64),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap, self._subtitle)
            p.end()
            return

        # What the camera sees, the tight band and the good spot
        p.setPen(QPen(QColor("#33415A"), 1.2))
        p.setBrush(QColor("#141B28"))
        p.drawPolygon(self._band(0.0, self.RANGE_M, 0.0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(217, 119, 6, 46))
        p.drawPolygon(self._band(TOO_CLOSE_M, IDEAL_MIN_M, ARM_REACH_M))
        p.setPen(QPen(QColor("#22C55E"), 1.4))
        p.setBrush(QColor(34, 197, 94, 52))
        p.drawPolygon(self._band(IDEAL_MIN_M, IDEAL_MAX_M, ARM_REACH_M))

        p.setBrush(Qt.BrushStyle.NoBrush)
        for metre in range(1, int(self.RANGE_M) + 1):
            half = HALF_WIDTH_PER_M * metre
            p.setPen(QPen(QColor("#2A3448"), 1.0, Qt.PenStyle.DashLine))
            a, b = self.to_screen(half, metre), self.to_screen(-half, metre)
            p.drawLine(a, b)
            self._text(p, a.x() - 16, a.y(), f"{metre} m", "#8593AB", 10, False, 40)
        self._text(p, self.width() * 0.5, self.to_screen(0, IDEAL_MAX_M).y() - 11, "Good spot", "#86EFAC", 11, True)

        cam = self.to_screen(0.0, 0.0)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#E2E8F0"))
        p.drawRoundedRect(QRectF(cam.x() - 21, cam.y() - 9, 42, 9), 3, 3)
        self._text(p, cam.x() + 52, cam.y() - 5, "Camera", "#A9B5C9", 10, False, 60)

        for slot, trail in self._trails.items():
            fill, edge = SLOT_COLORS[slot % len(SLOT_COLORS)]
            pts = [self.to_screen(x, z) for _t, x, z in trail]
            for i in range(1, len(pts)):
                color = QColor(edge)
                color.setAlphaF(0.55 * i / len(pts))
                p.setPen(QPen(color, 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(pts[i - 1], pts[i])
        for b in self._bodies:
            slot = int(b.get("slot", 0))
            fill, edge = SLOT_COLORS[slot % len(SLOT_COLORS)]
            z = float(b.get("depth_m") or 0.0)
            c = self.to_screen(float(b.get("center_x_m") or 0.0), min(z, self.RANGE_M))
            c = QPointF(min(max(c.x(), 20.0), self.width() - 20.0), min(c.y(), self.height() - 30.0))
            p.setPen(QPen(QColor(edge), 2.0))
            p.setBrush(QColor(fill))
            p.drawEllipse(c, 13.0, 13.0)
            self._text(p, c.x(), c.y(), f"P{slot + 1}", "#FFFFFF", 11, True, 30)
            self._text(p, c.x(), c.y() + 21, f"{z:.2f} m", "#E2E8F0", 11, True, 70)
        p.end()


__all__ = [
    "Advice",
    "AdviceHold",
    "GOOD",
    "HALF_FOV_DEG",
    "HALF_WIDTH_PER_M",
    "LOW_LIGHT",
    "NOBODY",
    "RoomMapWidget",
    "body_advice",
    "room_advice",
]
