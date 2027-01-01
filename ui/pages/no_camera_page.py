"""
Full-window page of LPSCam Preview while no PlayStation 4 Camera is plugged in, in the look of the first page of the
Skalitz Tuner (Legacy PSCam Sensor, tools/tuner_home.py): a slow dark blue background, the camera with an X, what to do
in one line and a single button, Diagnostics. The window goes back to the components by itself once a camera is there.
"""
from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
from PySide6.QtCore import QEasingCurve, QElapsedTimer, QEvent, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QAbstractButton, QWidget

from ui.theme import PALETTE_DARK
from ui.widgets import is_keyboard_focus

FRAME_MS = 16        # while the page comes in
IDLE_FRAME_MS = 80   # only the background moves, about a pixel a frame
INTRO_MS = 1100

TITLE = "Camera Not Connected"
LINE = "Plug your PlayStation 4 Camera into a USB 3.0 port."
OPENS_BY_ITSELF = " The preview opens by itself."


def _font(family: str, px: float, weight: QFont.Weight) -> QFont:
    font = QFont(family)
    font.setPixelSize(max(8, int(round(px))))
    font.setWeight(weight)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return font


class _Backdrop:
    """Two slow glows over dark blue, dithered once (a plain 8-bit gradient this dark shows bands) and then only moved."""

    _GLOWS = (
        # color, strength, size (of the height), center, travel, seconds per turn
        ((26, 115, 232), 0.40, 1.55, (0.34, 1.00), (0.14, 0.07), 64.0),
        ((56, 82, 214), 0.25, 1.30, (0.84, 0.16), (0.11, 0.12), 83.0),
    )

    def __init__(self) -> None:
        self._t0 = time.perf_counter()
        self._key: Optional[tuple[int, int]] = None
        self._base = QPixmap()
        self._glow_pix: list[QPixmap] = []
        self._dots = np.random.default_rng(7)

    def _build(self, w: int, h: int) -> None:
        """Size in device pixels."""
        ramp = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        noise = self._dots.random((h, w), dtype=np.float32)
        base = np.empty((h, w, 4), dtype=np.uint8)
        for i, (top, bottom) in enumerate(((30.0, 19.0), (20.0, 12.0), (14.0, 9.0))):  # B, G, R
            base[..., i] = (top + (bottom - top) * ramp + noise).astype(np.uint8)
        base[..., 3] = 255
        self._base = self._to_pixmap(base, QImage.Format.Format_RGB32)

        self._glow_pix = []
        for (r, g, b), strength, size, *_ in self._GLOWS:
            n = int(min(1700, max(64, round(size * h))))
            axis = np.linspace(-1.0, 1.0, n, dtype=np.float32) ** 2
            alpha = np.clip(1.0 - (axis[None, :] + axis[:, None]), 0.0, 1.0) ** 2 * (255.0 * strength)
            noise = self._dots.random((n, n), dtype=np.float32) * (alpha > 0.0)
            glow = np.empty((n, n, 4), dtype=np.uint8)
            for i, c in enumerate((b, g, r, 255)):  # premultiplied; the same noise keeps color <= alpha
                glow[..., i] = (alpha * (c / 255.0) + noise).astype(np.uint8)
            self._glow_pix.append(self._to_pixmap(glow, QImage.Format.Format_ARGB32_Premultiplied))

    @staticmethod
    def _to_pixmap(pixels: np.ndarray, fmt: QImage.Format) -> QPixmap:
        h, w = pixels.shape[:2]
        return QPixmap.fromImage(QImage(pixels.data, w, h, 4 * w, fmt).copy())

    def paint(self, painter: QPainter, w: int, h: int, dpr: float, *, resizing: bool = False) -> None:
        """`resizing`: the pictures of the last size are stretched, building them takes some 100 ms."""
        key = (max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))
        if key != self._key and not (resizing and self._key):
            self._key = key
            self._build(*key)
        painter.drawPixmap(QRectF(0.0, 0.0, w, h), self._base, QRectF(self._base.rect()))
        t = time.perf_counter() - self._t0
        for pix, (_c, _s, size, (cx, cy), (dx, dy), period) in zip(self._glow_pix, self._GLOWS, strict=True):
            turn = 2.0 * math.pi * t / period
            side = round(size * h * dpr) / dpr
            x = round(((cx + dx * math.sin(turn)) * w - side * 0.5) * dpr) / dpr
            y = round(((cy + dy * math.cos(turn * 0.8)) * h - side * 0.5) * dpr) / dpr
            painter.drawPixmap(QRectF(x, y, side, side), pix, QRectF(pix.rect()))


CAMERA_W, CAMERA_H = 112.0, 44.0  # units of draw_camera_with_x


def draw_camera_with_x(px_w: int) -> QPixmap:
    """The camera of assets/icons/device_pscamera.png as a drawing (that picture is 100 px wide), with an X badge."""
    u = px_w / CAMERA_W
    pix = QPixmap(px_w, int(math.ceil(CAMERA_H * u)))
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.scale(u, u)
    p.setPen(Qt.PenStyle.NoPen)

    body = QPainterPath()  # odd-even: the rings around the lenses are holes
    body.addRoundedRect(QRectF(0.0, 0.0, 99.0, 25.0), 2.2, 2.2)
    for x in (25.0, 74.0):
        body.addEllipse(QPointF(x, 12.5), 9.5, 9.5)
        body.addEllipse(QPointF(x, 12.5), 4.2, 4.2)
    p.setBrush(QColor(124, 179, 255))
    p.drawPath(body)
    p.drawRoundedRect(QRectF(33.5, 30.0, 32.0, 7.0), 3.5, 3.5)

    badge = QPointF(96.0, 28.0)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
    p.drawEllipse(badge, 16.0, 16.0)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
    p.setBrush(QColor("#E5484D"))
    p.drawEllipse(badge, 13.0, 13.0)
    p.setPen(QPen(QColor("#FFFFFF"), 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for dy in (4.6, -4.6):
        p.drawLine(QPointF(badge.x() - 4.6, badge.y() - dy), QPointF(badge.x() + 4.6, badge.y() + dy))
    p.end()
    return pix


class BigCardButton(QAbstractButton):
    """Large version of the open sidebar button (DeviceNavCard): icon, title, one line and an arrow."""

    def __init__(self, title: str, subtitle: str, icon: QPixmap, *, font_heading: str, font_body: str, parent: QWidget):
        super().__init__(parent)
        self.setText(title)
        self.subtitle = subtitle
        self._icon = icon
        self._font_heading = font_heading
        self._font_body = font_body
        self._kbd_focus = False
        self.appear = 1.0
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAccessibleName(title)
        self.setAccessibleDescription(subtitle)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not event.isAutoRepeat():
            self.click()
            return
        super().keyPressEvent(event)

    def focusNextPrevChild(self, forward: bool) -> bool:
        self._kbd_focus = True  # Tab on the only control of a page brings no focus event
        self.update()
        return super().focusNextPrevChild(forward)

    def focusInEvent(self, event) -> None:
        self._kbd_focus = is_keyboard_focus(self, event)
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event) -> None:
        self._kbd_focus = False
        super().focusOutEvent(event)
        self.update()

    def event(self, event) -> bool:
        if event.type() in (QEvent.Type.Enter, QEvent.Type.Leave):
            self.update()
        return super().event(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.setOpacity(self.appear)
        h = float(self.height())
        u = h / 58.0  # the sidebar button is 58 px high
        box = QRectF(self.rect()).adjusted(2.5, 2.5, -2.5, -2.5)
        radius = box.height() * 11.0 / 58.0
        hovered = self.underMouse()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(PALETTE_DARK["ps_blue_active" if self.isDown() else "ps_blue_hover" if hovered else "ps_blue"]))
        p.drawRoundedRect(box, radius, radius)

        icon = QRectF(13.0 * u, (h - 26.0 * u) * 0.5, 38.0 * u, 26.0 * u)
        p.drawPixmap(icon, self._icon, QRectF(self._icon.rect()))

        left = icon.right() + 12.0 * u
        text_w = self.width() - left - 30.0 * u
        title_font = _font(self._font_heading, 12.4 * u, QFont.Weight.DemiBold)
        body_font = _font(self._font_body, 7.9 * u, QFont.Weight.Normal)
        title_h, body_h = QFontMetricsF(title_font).height(), QFontMetricsF(body_font).height()
        top = (h - title_h - 1.5 * u - body_h) * 0.5
        flags = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        p.setPen(QColor("#FFFFFF"))
        p.setFont(title_font)
        p.drawText(QRectF(left, top, text_w, title_h), flags, self.text())
        p.setPen(QColor(PALETTE_DARK["text_nav_sub_active"]))
        p.setFont(body_font)
        p.drawText(QRectF(left, top + title_h + 1.5 * u, text_w, body_h), flags, self.subtitle)

        p.setPen(QPen(QColor("#FFFFFF"), 1.15 * u, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        cx, cy = self.width() - (15.5 if hovered else 17.0) * u, h * 0.5
        p.drawPolyline([QPointF(cx - 2.2 * u, cy - 4.0 * u), QPointF(cx + 1.8 * u, cy), QPointF(cx - 2.2 * u, cy + 4.0 * u)])

        if self._kbd_focus:
            p.setPen(QPen(QColor("#FFFFFF"), 2.5))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5), radius + 1.0, radius + 1.0)
        p.end()


class NoCameraPage(QWidget):
    """What fills the window while there is no camera."""

    diagnostics_requested = Signal()

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        pix_diagnostics: QPixmap,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
    ):
        super().__init__(parent)
        self._font_title = font_title
        self._font_body = font_body
        self._backdrop = _Backdrop()
        self._camera = QPixmap()
        self._intro = QElapsedTimer()
        self._intro.start()
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.set_opens_by_itself(True)

        self.btn_diagnostics = BigCardButton(
            "Diagnostics", "Finds out why the camera is not showing up.", pix_diagnostics,
            font_heading=font_heading, font_body=font_body, parent=self,
        )
        self.btn_diagnostics.clicked.connect(self.diagnostics_requested)
        self.setFocusProxy(self.btn_diagnostics)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._on_frame)
        self._resizing = QTimer(self)  # runs until the size has settled
        self._resizing.setSingleShot(True)
        self._resizing.setInterval(150)
        self._resizing.timeout.connect(self.update)

    def set_opens_by_itself(self, yes: bool) -> None:
        """No: the camera is turned off in this window."""
        self.line = LINE + (OPENS_BY_ITSELF if yes else "")
        self.setAccessibleName(f"{TITLE}. {self.line}")
        self.update()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._intro.restart()
        self._place()
        self._timer.start(FRAME_MS)

    def hideEvent(self, event) -> None:
        self._timer.stop()
        super().hideEvent(event)

    def _on_frame(self) -> None:
        if self.window().isMinimized():
            return
        if self._intro.elapsed() > INTRO_MS + 60 and self._timer.interval() != IDLE_FRAME_MS:
            self._timer.setInterval(IDLE_FRAME_MS)
        self._place()
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._resizing.start()
        self._place()

    def _part(self, start: float, length: float = 0.55) -> float:
        """Progress of one piece of the entrance: the pieces rise one after the other."""
        t = (self._intro.elapsed() / INTRO_MS - start) / length
        return QEasingCurve(QEasingCurve.Type.OutCubic).valueForProgress(max(0.0, min(1.0, t)))

    def _scale(self) -> float:
        return max(0.72, min(2.4, min(self.width() / 1280.0, self.height() / 720.0)))

    def _top(self) -> float:
        return self.height() * 0.48 - 200.0 * self._scale()

    def _place(self) -> None:
        sc, card = self._scale(), self.btn_diagnostics
        card_w, card_h = int(round(620 * sc)), int(round(116 * sc))
        card.appear = self._part(0.32)
        y = self._top() + 284 * sc + 26 * sc * (1.0 - card.appear)
        card.setGeometry(QRect((self.width() - card_w) // 2, int(round(y)), card_w, card_h))

    def paintEvent(self, _event) -> None:
        w, h, sc, dpr, top = self.width(), self.height(), self._scale(), self.devicePixelRatioF(), self._top()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self._backdrop.paint(p, w, h, dpr, resizing=self._resizing.isActive())

        shown = self._part(0.0)
        rise = 22 * sc * (1.0 - shown)
        px_w = int(round(226 * sc * dpr))
        if self._camera.width() != px_w:
            self._camera = draw_camera_with_x(px_w)
        cam_w, cam_h = self._camera.width() / dpr, self._camera.height() / dpr
        p.setOpacity(shown)
        # Centered on the camera itself: the badge hangs out on the right
        x = (w - cam_w * 99.0 / CAMERA_W) * 0.5
        p.drawPixmap(QRectF(x, top + rise, cam_w, cam_h), self._camera, QRectF(self._camera.rect()))

        shown = self._part(0.14)
        rise = 22 * sc * (1.0 - shown)
        p.setOpacity(shown)
        center = Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter
        p.setPen(QColor("#FFFFFF"))
        p.setFont(_font(self._font_title, 54 * sc, QFont.Weight.DemiBold))
        p.drawText(QRectF(0, top + 118 * sc + rise, w, 74 * sc), center, TITLE)
        p.setPen(QColor(182, 199, 226))
        p.setFont(_font(self._font_body, 19 * sc, QFont.Weight.Normal))
        p.drawText(QRectF(0, top + 196 * sc + rise, w, 30 * sc), center, self.line)
        p.end()


__all__ = ["BigCardButton", "NoCameraPage", "draw_camera_with_x"]
