"""
Full-window page of LPSCam Preview while no PlayStation 4 Camera is plugged in: the camera with an X, what to do in one
line and a single button, Diagnostics. Laid out like the first page of the Skalitz Tuner, in the colors of this app. The
window goes back to the components by itself once a camera is there.
"""
from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QEasingCurve, QElapsedTimer, QEvent, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QAbstractButton, QWidget

from ui.theme import PALETTE
from ui.widgets import is_keyboard_focus

FRAME_MS = 16  # while the page comes in, nothing moves after that
INTRO_MS = 700

TITLE = "Camera Not Connected"
LINE = "Plug your PlayStation 4 Camera into a USB 3.0 port."
OPENS_BY_ITSELF = " The preview opens by itself."


def _font(family: str, px: float, weight: QFont.Weight) -> QFont:
    font = QFont(family)
    font.setPixelSize(max(8, int(round(px))))
    font.setWeight(weight)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return font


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
    p.setBrush(QColor(PALETTE["ps_blue"]))
    p.drawPath(body)
    p.drawRoundedRect(QRectF(33.5, 30.0, 32.0, 7.0), 3.5, 3.5)

    badge = QPointF(96.0, 28.0)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
    p.drawEllipse(badge, 16.0, 16.0)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
    p.setBrush(QColor(PALETTE["status_err"]))
    p.drawEllipse(badge, 13.0, 13.0)
    p.setPen(QPen(QColor("#FFFFFF"), 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    for dy in (4.6, -4.6):
        p.drawLine(QPointF(badge.x() - 4.6, badge.y() - dy), QPointF(badge.x() + 4.6, badge.y() + dy))
    p.end()
    return pix


class BigCardButton(QAbstractButton):
    """Larger version of the open sidebar button (DeviceNavCard): icon, title, one line and an arrow."""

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
        p.setBrush(QColor(PALETTE["ps_blue_active" if self.isDown() else "ps_blue_hover" if hovered else "ps_blue"]))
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
        p.setPen(QColor(PALETTE["text_nav_sub_active"]))
        p.setFont(body_font)
        p.drawText(QRectF(left, top + title_h + 1.5 * u, text_w, body_h), flags, self.subtitle)

        p.setPen(QPen(QColor("#FFFFFF"), 1.15 * u, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
        cx, cy = self.width() - (15.5 if hovered else 17.0) * u, h * 0.5
        p.drawPolyline([QPointF(cx - 2.2 * u, cy - 4.0 * u), QPointF(cx + 1.8 * u, cy), QPointF(cx - 2.2 * u, cy + 4.0 * u)])

        if self._kbd_focus:
            p.setPen(QPen(QColor(PALETTE["text_main"]), 2.0))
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
        if self._intro.elapsed() > INTRO_MS:
            self._timer.stop()
        self._place()
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place()

    def _part(self, start: float, length: float = 0.55) -> float:
        """Progress of one piece of the entrance: the pieces rise one after the other."""
        t = (self._intro.elapsed() / INTRO_MS - start) / length
        return QEasingCurve(QEasingCurve.Type.OutCubic).valueForProgress(max(0.0, min(1.0, t)))

    def _scale(self) -> float:
        return max(0.72, min(2.0, min(self.width() / 1280.0, self.height() / 720.0)))

    def _top(self) -> float:
        return self.height() * 0.49 - 186.0 * self._scale()

    def _place(self) -> None:
        sc, card = self._scale(), self.btn_diagnostics
        card_w, card_h = int(round(520 * sc)), int(round(104 * sc))
        card.appear = self._part(0.32)
        y = self._top() + 268 * sc + 20 * sc * (1.0 - card.appear)
        card.setGeometry(QRect((self.width() - card_w) // 2, int(round(y)), card_w, card_h))

    def paintEvent(self, _event) -> None:
        w, sc, dpr, top = self.width(), self._scale(), self.devicePixelRatioF(), self._top()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor(PALETTE["bg_window"]))

        shown = self._part(0.0)
        rise = 22 * sc * (1.0 - shown)
        px_w = int(round(210 * sc * dpr))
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
        p.setPen(QColor(PALETTE["ps_blue"]))
        p.setFont(_font(self._font_title, 48 * sc, QFont.Weight.DemiBold))
        p.drawText(QRectF(0, top + 114 * sc + rise, w, 74 * sc), center, TITLE)
        p.setPen(QColor(PALETTE["text_muted"]))
        p.setFont(_font(self._font_body, 19 * sc, QFont.Weight.Normal))
        p.drawText(QRectF(0, top + 189 * sc + rise, w, 30 * sc), center, self.line)
        p.end()


__all__ = ["BigCardButton", "NoCameraPage", "draw_camera_with_x"]
