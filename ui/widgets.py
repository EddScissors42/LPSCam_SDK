"""
Reusable PlayStation-themed Qt 6 widgets for LPSCam SDK.
Includes the embedded `CameraPreviewCanvas` for smooth 60 FPS live PS4 Camera rendering.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import cv2
import numpy as np
from PySide6.QtCore import (
    QAbstractAnimation,
    QEasingCurve,
    QParallelAnimationGroup,
    QPoint,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ui.theme import PALETTE, is_dark_mode


def pil_to_qpixmap(pil_img, dpr: float = 4.0) -> QPixmap:
    if pil_img is None:
        return QPixmap()
    img_rgba = pil_img.convert("RGBA")
    data = img_rgba.tobytes("raw", "RGBA")
    qimg = QImage(
        data,
        img_rgba.width,
        img_rgba.height,
        img_rgba.width * 4,
        QImage.Format.Format_RGBA8888,
    ).copy()
    pm = QPixmap.fromImage(qimg)
    if dpr > 1.0:
        pm.setDevicePixelRatio(dpr)
    return pm


DRIVER_MISSING_TEXT = (
    "Camera Driver Missing",
    "Run LPSCam SDK Setup again to install the PlayStation 4 Camera driver.",
)
CAMERA_OFF_TEXT = (
    "Camera Off",
    "This window is not using the camera. Turn it on with the button at the bottom left.",
)
# Hardware states that say why a page is empty ("OFF" is the button of this window, the others come from the probe)
IDLE_TEXTS = {"DRIVER_MISSING": DRIVER_MISSING_TEXT, "OFF": CAMERA_OFF_TEXT}


SLIDE_MS = 240  # as in Legacy PSCam Sensor


class _SlidingPictures(QWidget):
    """
    Covers its parent with two pictures of it, before and after a change: the old one leaves while the new one comes in
    by `distance` pixels, from the right (> 0) or from the left (< 0). Clicks go through to the real thing.
    """

    def __init__(self, parent: "SlidingStackedWidget", old: QPixmap, new: QPixmap, distance: int, duration: int):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self._old, self._new, self._distance = old, new, distance
        self._left = float(distance)  # still to go
        self.setGeometry(parent.rect())
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(duration)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.setStartValue(float(distance))
        self._anim.setEndValue(0.0)
        self._anim.valueChanged.connect(self._on_step)
        self._anim.finished.connect(parent._end_pictures)
        self._anim.start()
        self.show()
        self.raise_()

    def _on_step(self, left) -> None:
        self._left = float(left)
        self.update()

    def paintEvent(self, _event) -> None:
        dpr = self.devicePixelRatioF()
        x = round(self._left * dpr) / dpr
        painter = QPainter(self)
        painter.drawPixmap(QPointF(x - self._distance, 0.0), self._old)
        painter.drawPixmap(QPointF(x, 0.0), self._new)
        painter.end()


class SlidingStackedWidget(QStackedWidget):
    """QStackedWidget with the cubic-eased horizontal slides of Legacy PSCam Sensor."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._is_animating = False
        self.anim_group: Optional[QParallelAnimationGroup] = None
        self._anim_target_index = -1
        self._anim_from_widget: Optional[QWidget] = None
        self._anim_to_widget: Optional[QWidget] = None
        self._pictures: Optional[_SlidingPictures] = None

    def slide_over(self, change: Callable[[], None], *, from_right: bool, distance: int = 0) -> None:
        """
        Runs `change` and slides from what was on the screen to what is there now (by `distance` pixels, 0: a whole page).
        For changes of more than the page on top, such as the sidebar: the page that leaves keeps its old look.
        """
        self.finish_slide()
        if not self.isVisible() or self.size().isEmpty():
            change()
            return
        old = self.grab()  # with a slide that is still running
        self._end_pictures()
        change()
        if distance and not from_right:  # something came in on the left: the strip on the right is empty meanwhile
            old.fill(QColor(PALETTE["bg_window"]))
        by = distance or self.width()
        self._pictures = _SlidingPictures(self, old, self.grab(), by if from_right else -by, SLIDE_MS)

    def _end_pictures(self) -> None:
        pictures, self._pictures = self._pictures, None
        if pictures is not None:
            pictures.hide()
            pictures.deleteLater()

    def resizeEvent(self, event) -> None:
        self._end_pictures()
        super().resizeEvent(event)

    def stop_animation(self) -> None:
        self._end_pictures()
        if self.anim_group is not None:
            grp = self.anim_group
            self.anim_group = None
            self._is_animating = False
            try:
                grp.finished.disconnect()
            except Exception:
                pass
            try:
                grp.stop()
            except Exception:
                pass
        self._anim_target_index = -1
        self._anim_from_widget = None
        self._anim_to_widget = None

    def finish_slide(self) -> None:
        """A slide that is still running ends at once, on the page it was going to."""
        if self._is_animating and self.anim_group is not None:
            prev_group = self.anim_group
            prev_target = self._anim_target_index
            prev_from = self._anim_from_widget
            prev_to = self._anim_to_widget
            self.anim_group = None
            self._is_animating = False
            self._anim_target_index = -1
            self._anim_from_widget = None
            self._anim_to_widget = None
            try:
                prev_group.finished.disconnect()
            except Exception:
                pass
            try:
                prev_group.stop()
            except Exception:
                pass
            if prev_target >= 0:
                self.setCurrentIndex(prev_target)
            if prev_from is not None and prev_from is not prev_to:
                prev_from.hide()
                prev_from.move(0, 0)
            if prev_to is not None:
                prev_to.move(0, 0)

    def slide_to_index(self, index: int, duration: int = SLIDE_MS) -> bool:
        if index < 0 or index >= self.count():
            return False
        self._end_pictures()
        self.finish_slide()
        if index == self.currentIndex():
            return True

        current_idx = self.currentIndex()
        next_widget = self.widget(index)
        current_widget = self.widget(current_idx)
        w, h = self.width(), self.height()
        if w <= 0 or h <= 0:
            self.setCurrentIndex(index)
            return True

        offset = w if index > current_idx else -w
        next_widget.setGeometry(offset, 0, w, h)
        next_widget.show()
        next_widget.raise_()

        self._is_animating = True
        self._anim_target_index = index
        self._anim_from_widget = current_widget
        self._anim_to_widget = next_widget

        group = QParallelAnimationGroup(self)
        anim_next = QPropertyAnimation(next_widget, b"pos", group)
        anim_next.setDuration(duration)
        anim_next.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim_next.setStartValue(QPoint(offset, 0))
        anim_next.setEndValue(QPoint(0, 0))

        anim_curr = QPropertyAnimation(current_widget, b"pos", group)
        anim_curr.setDuration(duration)
        anim_curr.setEasingCurve(QEasingCurve.Type.OutCubic)
        anim_curr.setStartValue(QPoint(0, 0))
        anim_curr.setEndValue(QPoint(-offset, 0))

        group.addAnimation(anim_next)
        group.addAnimation(anim_curr)
        self.anim_group = group

        def on_finished():
            if self.anim_group is not group:
                return
            self.setCurrentIndex(index)
            if current_widget is not next_widget:
                current_widget.hide()
                current_widget.move(0, 0)
            next_widget.move(0, 0)
            self.anim_group = None
            self._is_animating = False
            self._anim_target_index = -1
            self._anim_from_widget = None
            self._anim_to_widget = None

        group.finished.connect(on_finished)
        group.start(QAbstractAnimation.DeletionPolicy.DeleteWhenStopped)
        return True


def is_keyboard_focus(widget, event) -> bool:
    return widget.window().isActiveWindow() and event.reason() in (
        Qt.FocusReason.TabFocusReason,
        Qt.FocusReason.BacktabFocusReason,
    )


class DeviceNavCard(QFrame):
    """Sidebar rounded navigation card matching Legacy PSCam Sensor."""

    clicked = Signal()

    def __init__(self, title: str, subtitle: str, font_heading: str, font_body: str, parent=None):
        super().__init__(parent)
        self.font_heading = font_heading
        self.font_body = font_body
        self._is_active = False
        self._kbd_focus = False
        self._pix_act = QPixmap()
        self._pix_inact = QPixmap()

        self.setFixedHeight(58)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setAccessibleName(title)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 8, 12, 8)
        layout.setSpacing(10)

        self.lbl_icon = QLabel(self)
        self.lbl_icon.setFixedSize(38, 26)
        self.lbl_icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_icon.setStyleSheet("background: transparent; border: none;")
        layout.addWidget(self.lbl_icon)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)
        self.lbl_title = QLabel(title, self)
        self.lbl_sub = QLabel(subtitle, self)
        text_col.addWidget(self.lbl_title)
        text_col.addWidget(self.lbl_sub)
        layout.addLayout(text_col, stretch=1)

    def set_icons(self, pix_act: QPixmap, pix_inact: QPixmap) -> None:
        self._pix_act = pix_act
        self._pix_inact = pix_inact
        self._refresh_visuals(hovered=False)

    def set_active(self, active: bool) -> None:
        self._is_active = bool(active)
        self._refresh_visuals(hovered=False)

    def refresh_theme(self) -> None:
        self._refresh_visuals(hovered=False)

    def _refresh_visuals(self, hovered: bool = False) -> None:
        if self._is_active:
            self.setStyleSheet(
                f"DeviceNavCard {{ background-color: {PALETTE['ps_blue']}; border: none; border-radius: 11px; }}"
            )
            self.lbl_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 12px; font-weight: 600; "
                f"color: {PALETTE['text_white']}; background: transparent; border: none;"
            )
            self.lbl_sub.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10px; "
                f"color: {PALETTE['text_nav_sub_active']}; background: transparent; border: none;"
            )
            if not self._pix_act.isNull():
                self.lbl_icon.setPixmap(self._pix_act)
        else:
            bg = PALETTE["tab_gray_hover"] if hovered else "transparent"
            self.setStyleSheet(
                f"DeviceNavCard {{ background-color: {bg}; border: none; border-radius: 11px; }}"
            )
            self.lbl_title.setStyleSheet(
                f"font-family: '{self.font_heading}'; font-size: 12px; font-weight: 600; "
                f"color: {PALETTE['text_main']}; background: transparent; border: none;"
            )
            self.lbl_sub.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 10px; "
                f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
            if not self._pix_inact.isNull():
                self.lbl_icon.setPixmap(self._pix_inact)

    def enterEvent(self, event):
        if not self._is_active:
            self._refresh_visuals(hovered=True)
        super().enterEvent(event)

    def leaveEvent(self, event):
        if not self._is_active:
            self._refresh_visuals(hovered=False)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space) and not event.isAutoRepeat():
            self.clicked.emit()
            event.accept()
            return
        super().keyPressEvent(event)

    def focusInEvent(self, event):
        self._kbd_focus = is_keyboard_focus(self, event)
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event):
        self._kbd_focus = False
        super().focusOutEvent(event)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._kbd_focus:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            painter.setPen(QPen(QColor(PALETTE["text_main"]), 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 11.0, 11.0)
            painter.end()


class SegmentedControl(QFrame):
    """Segmented pill selector matching Legacy PSCam Sensor."""

    indexChanged = Signal(int)

    def __init__(
        self,
        options: Sequence[str],
        *,
        tooltips: Optional[Sequence[str]] = None,
        font_heading: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self._font_heading = font_heading
        self._current_index = 0
        self._buttons: List[QPushButton] = []

        self.setObjectName("segmentedControl")
        self.setFixedHeight(32)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)

        for idx, label in enumerate(options):
            btn = QPushButton(label, self)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(26)
            if tooltips and idx < len(tooltips) and tooltips[idx]:
                btn.setToolTip(tooltips[idx])
            btn.clicked.connect(lambda _checked=False, i=idx: self._on_button_clicked(i))
            layout.addWidget(btn)
            self._buttons.append(btn)

        self.setCurrentIndex(0, emit=False)
        self.refresh_theme()
        for btn in self._buttons:
            btn.ensurePolished()
            btn.setMinimumWidth(btn.sizeHint().width())  # a narrow row must not cut the labels

    def _on_button_clicked(self, index: int) -> None:
        if index == self._current_index:
            self._buttons[index].setChecked(True)
            return
        self.setCurrentIndex(index, emit=True)

    def currentIndex(self) -> int:
        return self._current_index

    def setCurrentIndex(self, index: int, *, emit: bool = False) -> None:
        if not self._buttons:
            return
        index = max(0, min(int(index), len(self._buttons) - 1))
        changed = index != self._current_index
        self._current_index = index
        for i, btn in enumerate(self._buttons):
            btn.setChecked(i == index)
        self._refresh_button_styles()
        if emit and changed:
            self.indexChanged.emit(index)

    def refresh_theme(self) -> None:
        self.setStyleSheet(
            f"QFrame#segmentedControl {{ background-color: {PALETTE['input_bg']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 9px; }}"
        )
        self._refresh_button_styles()

    def _refresh_button_styles(self) -> None:
        for i, btn in enumerate(self._buttons):
            if i == self._current_index:
                btn.setStyleSheet(
                    f"QPushButton {{ background-color: {PALETTE['ps_blue']}; color: #FFFFFF; "
                    f"font-family: '{self._font_heading}', sans-serif; font-size: 11px; font-weight: 600; "
                    "border: none; border-radius: 6px; padding: 0px 11px; }"
                    f"QPushButton:hover {{ background-color: {PALETTE['ps_blue_hover']}; }}"
                )
            else:
                btn.setStyleSheet(
                    f"QPushButton {{ background-color: transparent; color: {PALETTE['text_muted']}; "
                    f"font-family: '{self._font_heading}', sans-serif; font-size: 11px; font-weight: 600; "
                    "border: none; border-radius: 6px; padding: 0px 11px; }"
                    f"QPushButton:hover {{ background-color: {PALETTE['tab_gray_hover']}; color: {PALETTE['text_main']}; }}"
                )


class ToggleSwitch(QCheckBox):
    """Pill toggle switch subclassing QCheckBox."""

    def __init__(self, text: str = "", parent=None):
        super().__init__(text, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._track_w = 40
        self._track_h = 22
        self._hovered = False
        self._kbd_focus = False
        self.setFixedSize(self._track_w, self._track_h)

    def focusInEvent(self, event):
        self._kbd_focus = is_keyboard_focus(self, event)
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event):
        self._kbd_focus = False
        super().focusOutEvent(event)
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(self._track_w, self._track_h)

    def hitButton(self, pos: QPoint) -> bool:
        return self.rect().contains(pos)

    def enterEvent(self, event):
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def refresh_theme(self) -> None:
        self.update()

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        if not self.isEnabled():
            painter.setOpacity(0.35)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self._track_w), float(self._track_h)
        radius = h / 2.0
        checked = self.isChecked()
        if checked:
            track_color = QColor(PALETTE["ps_blue_hover"] if self._hovered else PALETTE["ps_blue"])
            border_color = track_color
        else:
            track_color = QColor(PALETTE["tab_gray_hover"] if self._hovered else PALETTE["slider_groove"])
            border_color = QColor(PALETTE["input_border"])

        painter.setPen(QPen(border_color, 1.0))
        painter.setBrush(track_color)
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), radius, radius)
        if self._kbd_focus:
            painter.setPen(QPen(QColor(PALETTE["text_main"]), 2.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(QRectF(1.0, 1.0, w - 2.0, h - 2.0), radius - 1.0, radius - 1.0)

        knob_d = h - 6.0
        knob_x = (w - knob_d - 3.0) if checked else 3.0
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#FFFFFF"))
        painter.drawEllipse(QRectF(knob_x, 3.0, knob_d, knob_d))
        painter.end()


class SettingRow(QFrame):
    """Grouped settings row with title/subtitle on left and controls on right."""

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        *,
        font_heading: str = "",
        font_body: str = "",
        show_divider: bool = True,
        parent=None,
    ):
        super().__init__(parent)
        self._font_heading = font_heading
        self._font_body = font_body
        self.setObjectName("settingRow")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        surface_wrap = QVBoxLayout()
        surface_wrap.setContentsMargins(6, 3, 6, 3)
        surface_wrap.setSpacing(0)

        self._row_surface = QFrame(self)
        self._row_surface.setObjectName("settingRowSurface")
        row_layout = QHBoxLayout(self._row_surface)
        row_layout.setContentsMargins(10, 9, 10, 9)
        row_layout.setSpacing(14)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)
        self.lbl_title = QLabel(title, self._row_surface)
        text_col.addWidget(self.lbl_title)

        self.lbl_subtitle: Optional[QLabel] = None
        if subtitle:
            self.lbl_subtitle = QLabel(subtitle, self._row_surface)
            self.lbl_subtitle.setWordWrap(True)
            text_col.addWidget(self.lbl_subtitle)
        row_layout.addLayout(text_col, stretch=1)

        self.control_layout = QHBoxLayout()
        self.control_layout.setContentsMargins(0, 0, 0, 0)
        self.control_layout.setSpacing(6)
        self.control_layout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row_layout.addLayout(self.control_layout)

        surface_wrap.addWidget(self._row_surface)
        outer.addLayout(surface_wrap)

        self._divider: Optional[QFrame] = None
        if show_divider:
            div_wrap = QHBoxLayout()
            div_wrap.setContentsMargins(16, 0, 16, 0)
            div_wrap.setSpacing(0)
            self._divider = QFrame(self)
            self._divider.setFixedHeight(1)
            div_wrap.addWidget(self._divider)
            outer.addLayout(div_wrap)

        self.refresh_theme()

    def refresh_theme(self) -> None:
        self.setStyleSheet("QFrame#settingRow { background: transparent; border: none; }")
        hover_bg = PALETTE["bg_card_hover"] if is_dark_mode() else PALETTE["input_bg"]
        self._row_surface.setStyleSheet(
            f"QFrame#settingRowSurface {{ background-color: transparent; border: none; border-radius: 9px; }}"
            f"QFrame#settingRowSurface:hover {{ background-color: {hover_bg}; }}"
        )
        self.lbl_title.setStyleSheet(
            f"font-family: '{self._font_heading}'; font-size: 12px; font-weight: 600; "
            f"color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        if self.lbl_subtitle is not None:
            self.lbl_subtitle.setStyleSheet(
                f"font-family: '{self._font_body}'; font-size: 10.5px; "
                f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        if self._divider is not None:
            self._divider.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; border: none;")


class CardSectionHeader(QFrame):
    """Highlighted top header band for grouped cards with PlayStation Blue vertical accent."""

    def __init__(
        self,
        title: str,
        subtitle: str = "",
        *,
        font_heading: str = "",
        font_body: str = "",
        show_divider: bool = True,
        subtitle_color_token: str = "text_muted",
        subtitle_bold: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self._font_heading = font_heading
        self._font_body = font_body
        self._show_divider = show_divider
        self._subtitle_color_token = subtitle_color_token
        self._subtitle_bold = subtitle_bold
        self.setObjectName("cardSectionHeader")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._band = QFrame(self)
        self._band.setObjectName("cardSectionHeaderBand")
        band_layout = QHBoxLayout(self._band)
        band_layout.setContentsMargins(16, 12, 16, 11)
        band_layout.setSpacing(10)

        self._accent = QFrame(self._band)
        self._accent.setFixedSize(4, 28)
        band_layout.addWidget(self._accent, alignment=Qt.AlignmentFlag.AlignVCenter)

        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(1)
        self.lbl_title = QLabel(title, self._band)
        text_col.addWidget(self.lbl_title)

        self.lbl_subtitle: Optional[QLabel] = None
        if subtitle:
            self.lbl_subtitle = QLabel(subtitle, self._band)
            self.lbl_subtitle.setWordWrap(True)
            text_col.addWidget(self.lbl_subtitle)
        band_layout.addLayout(text_col, stretch=1)

        self.right_layout = QHBoxLayout()
        self.right_layout.setContentsMargins(0, 0, 0, 0)
        self.right_layout.setSpacing(8)
        self.right_layout.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        band_layout.addLayout(self.right_layout)

        outer.addWidget(self._band)

        self._divider: Optional[QFrame] = None
        if show_divider:
            self._divider = QFrame(self)
            self._divider.setFixedHeight(1)
            outer.addWidget(self._divider)

        self.refresh_theme()

    def refresh_theme(self) -> None:
        self.setStyleSheet("QFrame#cardSectionHeader { background: transparent; border: none; }")
        bottom_radius = "0px" if self._show_divider else "13px"
        self._band.setStyleSheet(
            f"QFrame#cardSectionHeaderBand {{ background-color: {PALETTE['bg_card_subtle']}; border: none; "
            f"border-top-left-radius: 13px; border-top-right-radius: 13px; "
            f"border-bottom-left-radius: {bottom_radius}; border-bottom-right-radius: {bottom_radius}; }}"
        )
        self._accent.setStyleSheet(f"background-color: {PALETTE['ps_blue']}; border: none; border-radius: 2px;")
        self.lbl_title.setStyleSheet(
            f"font-family: '{self._font_heading}'; font-size: 14.5px; font-weight: 700; "
            f"color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        if self.lbl_subtitle is not None:
            weight = "600" if self._subtitle_bold else "400"
            sub_col = PALETTE.get(self._subtitle_color_token, PALETTE["text_muted"])
            self.lbl_subtitle.setStyleSheet(
                f"font-family: '{self._font_body}'; font-size: 11px; font-weight: {weight}; "
                f"color: {sub_col}; background: transparent; border: none;"
            )
        if self._divider is not None:
            self._divider.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; border: none;")


class StatusPill(QLabel):
    """Compact colored status badge (`ok`, `warn`, `err`, `neutral`)."""

    def __init__(self, text: str = "", tone: str = "neutral", font_heading: str = "", parent=None):
        super().__init__(text, parent)
        self._tone = tone
        self._font_heading = font_heading
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedHeight(24)
        self.refresh_theme()

    def set_tone(self, tone: str, text: Optional[str] = None) -> None:
        if text is not None and str(text) != self.text():
            self.setText(str(text))
        if tone != self._tone:  # called for every skeleton: a new style sheet costs far more than the text
            self._tone = tone
            self.refresh_theme()

    def refresh_theme(self) -> None:
        tone_map = {
            "ok": (PALETTE["status_ok"], PALETTE["status_ok_bg"], PALETTE["status_ok_border"]),
            "warn": (PALETTE["status_warn"], PALETTE["status_warn_bg"], PALETTE["status_warn_border"]),
            "err": (PALETTE["status_err"], PALETTE["status_err_bg"], PALETTE["status_err_border"]),
        }
        fg, bg, bd = tone_map.get(
            self._tone, (PALETTE["text_muted"], PALETTE["input_bg"], PALETTE["border_subtle"])
        )
        self.setStyleSheet(
            f"QLabel {{ font-family: '{self._font_heading}'; font-size: 10.5px; font-weight: 700; "
            f"color: {fg}; background-color: {bg}; border: 1px solid {bd}; "
            "border-radius: 12px; padding: 0px 10px; }"
        )


class CameraPreviewCanvas(QFrame):
    """
    Hardware-friendly embedded Qt 6 video viewport for live PlayStation 4 Camera frames.
    Preserves aspect ratio, rounds corners cleanly, and shows a clear idle/status message
    when no frame is streaming.
    """

    def __init__(self, font_heading: str = "", font_body: str = "", parent=None):
        super().__init__(parent)
        self._font_heading = font_heading
        self._font_body = font_body
        self._qimage: Optional[QImage] = None
        self._placeholder_title = "Plug in your PlayStation 4 Camera"
        self._placeholder_sub = "Connect your camera to a USB 3.0 port — the live preview starts automatically."
        self._overlay_badge = ""
        self.setObjectName("cameraPreviewCanvas")
        self.setMinimumHeight(220)  # fits above the controls card in the smallest window (880x560)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.refresh_theme()

    def set_frame_bgr(self, frame_bgr: Optional[np.ndarray], badge_text: str = "") -> None:
        self._overlay_badge = str(badge_text or "")
        if frame_bgr is None or frame_bgr.size == 0:
            self._qimage = None
            self.update()
            return
        # Scaled here to the size it is shown at: OpenCV does it far faster than the painter
        h, w = frame_bgr.shape[:2]
        dpr = self.devicePixelRatioF()
        scale = min((self.width() - 2) * dpr / w, (self.height() - 2) * dpr / h)   # paintEvent leaves 1 px on every side
        if 0.05 < scale < 0.95:
            w, h = max(1, round(w * scale)), max(1, round(h * scale))
            frame_bgr = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA if scale < 0.5 else cv2.INTER_LINEAR)
        self._frame_bgra = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2BGRA)  # the QImage only points to it
        self._qimage = QImage(self._frame_bgra.data, w, h, 4 * w, QImage.Format.Format_RGB32)
        self.update()

    def clear_frame(self, title: str = "Camera Preview Idle", subtitle: str = "") -> None:
        self._qimage = None
        self._overlay_badge = ""
        self._placeholder_title = title
        if subtitle:
            self._placeholder_sub = subtitle
        self.update()

    def refresh_theme(self) -> None:
        self.setStyleSheet(
            f"QFrame#cameraPreviewCanvas {{ background-color: #0D1017; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 14px; }}"
        )
        self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        clip = QPainterPath()
        clip.addRoundedRect(rect, 13.0, 13.0)
        painter.setClipPath(clip)
        painter.fillRect(rect, QColor("#0D1017"))

        if self._qimage is not None and not self._qimage.isNull():
            iw, ih = float(self._qimage.width()), float(self._qimage.height())
            scale = min(rect.width() / max(1.0, iw), rect.height() / max(1.0, ih))
            dw, dh = iw * scale, ih * scale
            dx = rect.x() + (rect.width() - dw) * 0.5
            dy = rect.y() + (rect.height() - dh) * 0.5
            painter.drawImage(QRectF(dx, dy, dw, dh), self._qimage)

            if self._overlay_badge:
                font = painter.font()
                font.setFamily(self._font_heading or "Segoe UI")
                font.setPixelSize(11)
                font.setBold(True)
                painter.setFont(font)
                fm = painter.fontMetrics()
                tw = fm.horizontalAdvance(self._overlay_badge)
                pill_rect = QRectF(rect.x() + 12.0, rect.y() + 12.0, tw + 20.0, 24.0)
                painter.setPen(QPen(QColor(255, 255, 255, 45), 1.0))
                painter.setBrush(QColor(13, 16, 23, 195))
                painter.drawRoundedRect(pill_rect, 12.0, 12.0)
                painter.setPen(QColor("#F2F4F8"))
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, self._overlay_badge)
        else:
            title_font = painter.font()
            title_font.setFamily(self._font_heading or "Segoe UI")
            title_font.setPixelSize(15)
            title_font.setBold(True)
            painter.setFont(title_font)
            painter.setPen(QColor("#E2E8F0"))
            painter.drawText(
                QRectF(rect.x() + 24, rect.center().y() - 26, rect.width() - 48, 24),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom,
                self._placeholder_title,
            )

            sub_font = painter.font()
            sub_font.setFamily(self._font_body or "Segoe UI")
            sub_font.setPixelSize(12)
            sub_font.setBold(False)
            painter.setFont(sub_font)
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(
                QRectF(rect.x() + 32, rect.center().y() + 4, rect.width() - 64, 44),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap,
                self._placeholder_sub,
            )

        painter.end()


__all__ = [
    "CameraPreviewCanvas",
    "CardSectionHeader",
    "DeviceNavCard",
    "SegmentedControl",
    "SettingRow",
    "SlidingStackedWidget",
    "StatusPill",
    "ToggleSwitch",
    "pil_to_qpixmap",
]
