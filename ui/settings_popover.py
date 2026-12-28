"""
Settings popover for LPSCam Camera Viewer (Qt 6).
Opened from the "..." button next to the sidebar version label. Shows a read-only
PlayStation 4 Camera driver status. Driver install, repair and removal are handled
only by LPSCam SDK Setup (the installer), never from the app.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.theme import PALETTE
from ui.widgets import CardSectionHeader, SettingRow, StatusPill

POPOVER_WIDTH = 340
_ANCHOR_GAP = 8


def describe_driver_status(hw_status: dict, drv_info: dict) -> dict:
    """Pure mapping from hardware/driver probe results to the texts shown in the popover."""
    hw = dict(hw_status or {})
    drv = dict(drv_info or {})
    state = str(hw.get("state") or "DISCONNECTED")
    installed = bool(drv.get("installed", False))
    fw_present = bool(drv.get("firmware_present", hw.get("firmware_cached", False)))

    if state == "READY":
        icon = "ok"
        title = "PlayStation 4 Camera Ready"
        subtitle = "Connected and ready! Open Camera Preview on the left to view your camera live."
        hw_pill = ("ok", "Camera: Connected")
    elif state == "BOOTLOADER_UPLOADING":
        icon = "ok" if installed else "warn"
        title = "PlayStation 4 Camera Connected"
        subtitle = "Driver is ready! Open Camera Preview or launch your game to activate the camera automatically."
        hw_pill = ("ok", "Camera: Connected")
    elif state == "DRIVER_MISSING":
        icon = "warn"
        title = "Driver Needed"
        subtitle = (
            "Your PlayStation 4 Camera is plugged in, but the Windows driver isn't installed. "
            "Run LPSCam SDK Setup again to install it."
        )
        hw_pill = ("warn", "Camera: Needs Driver")
    else:
        icon = "err"
        title = "PlayStation 4 Camera Not Connected"
        subtitle = "Plug your PlayStation 4 Camera into a USB 3.0 port using an AUX-to-USB adapter."
        hw_pill = ("err", "Camera: Disconnected")

    if installed and fw_present:
        drv_pill = ("ok", "Driver: Ready")
        firmware = "Cached — camera firmware is ready."
    elif installed:
        drv_pill = ("warn", "Driver: Ready (Firmware Pending)")
        firmware = "Pending — downloaded automatically on first use."
    else:
        drv_pill = ("err", "Driver: Not Installed")
        firmware = "Not available until the driver is installed."

    detail = str(drv.get("status_label") or "").strip()
    if not detail:
        detail = "Installed." if installed else "Not installed. Run LPSCam SDK Setup again to install it."

    return {
        "state": state,
        "icon": icon,
        "title": title,
        "subtitle": subtitle,
        "hw_pill": hw_pill,
        "drv_pill": drv_pill,
        "detail": detail,
        "firmware": firmware,
    }


class SettingsPopover(QFrame):
    """Frameless Qt.Popup with the read-only PlayStation 4 Camera driver status."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        on_refresh: Optional[Callable[[], None]] = None,
    ):
        super().__init__(
            parent,
            Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint | Qt.WindowType.NoDropShadowWindowHint,
        )
        self.setObjectName("settingsPopover")
        # Only the rounded rect from the stylesheet is painted; the corners outside the radius stay
        # transparent instead of showing the opaque top-level window colour.
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(POPOVER_WIDTH)
        self.font_heading = font_heading
        self.font_body = font_body
        self._on_refresh = on_refresh

        self._hw_status: dict = {"state": "DISCONNECTED"}
        self._drv_info: dict = {}
        self._pix = {"ok": QPixmap(), "warn": QPixmap(), "err": QPixmap()}
        self._theme_widgets = []
        self.last_hidden_at = 0.0
        self._anchor: Optional[QWidget] = None

        self._build_ui()
        self.refresh_theme()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(1, 1, 1, 10)
        lay.setSpacing(8)

        self.header = CardSectionHeader(
            "Settings",
            "PlayStation 4 Camera driver status",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self,
        )
        self._theme_widgets.append(self.header)
        lay.addWidget(self.header)

        body = QVBoxLayout()
        body.setContentsMargins(14, 4, 14, 0)
        body.setSpacing(10)

        st_top = QHBoxLayout()
        st_top.setSpacing(12)
        self.lbl_status_icon = QLabel(self)
        self.lbl_status_icon.setFixedSize(38, 38)
        st_top.addWidget(self.lbl_status_icon, alignment=Qt.AlignmentFlag.AlignTop)

        st_text = QVBoxLayout()
        st_text.setSpacing(2)
        self.lbl_hw_title = QLabel("Checking PlayStation 4 Camera...", self)
        self.lbl_hw_subtitle = QLabel("Looking for your camera and driver status...", self)
        self.lbl_hw_subtitle.setWordWrap(True)
        st_text.addWidget(self.lbl_hw_title)
        st_text.addWidget(self.lbl_hw_subtitle)
        st_top.addLayout(st_text, stretch=1)
        body.addLayout(st_top)

        pills_row = QHBoxLayout()
        pills_row.setSpacing(8)
        self.pill_driver = StatusPill("Driver: Checking", "neutral", self.font_heading, self)
        self.pill_hardware = StatusPill("Camera: Checking", "neutral", self.font_heading, self)
        self._theme_widgets.extend([self.pill_driver, self.pill_hardware])
        pills_row.addWidget(self.pill_driver)
        pills_row.addWidget(self.pill_hardware)
        pills_row.addStretch()
        body.addLayout(pills_row)
        lay.addLayout(body)

        self.row_driver = SettingRow(
            "Driver Package",
            "Checking Windows driver status...",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self,
        )
        self.row_firmware = SettingRow(
            "Camera Firmware",
            "Checking...",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self,
        )
        self._theme_widgets.extend([self.row_driver, self.row_firmware])
        lay.addWidget(self.row_driver)
        lay.addWidget(self.row_firmware)

        foot = QHBoxLayout()
        foot.setContentsMargins(14, 0, 14, 0)
        foot.setSpacing(10)
        self.lbl_footnote = QLabel("Driver install and repair are handled by LPSCam SDK Setup.", self)
        self.lbl_footnote.setWordWrap(True)
        foot.addWidget(self.lbl_footnote, stretch=1)

        self.btn_refresh = QPushButton(" Refresh", self)
        self.btn_refresh.setProperty("class", "btn_secondary")
        self.btn_refresh.setFixedHeight(30)
        self.btn_refresh.setIconSize(QSize(14, 14))
        self.btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_refresh is not None:
            self.btn_refresh.clicked.connect(self._on_refresh)
        foot.addWidget(self.btn_refresh, alignment=Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(foot)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_icons(self, pix_ok: QPixmap, pix_warn: QPixmap, pix_err: QPixmap, icon_reload: QIcon) -> None:
        self._pix = {"ok": pix_ok, "warn": pix_warn, "err": pix_err}
        self.btn_refresh.setIcon(icon_reload)
        self._apply_status_visuals()

    def update_status(self, hw_status: dict, drv_info: dict) -> None:
        self._hw_status = dict(hw_status or {})
        self._drv_info = dict(drv_info or {})
        self._apply_status_visuals()
        if self.isVisible() and self._anchor is not None:
            # The new texts can change the wrapped height: re-run the size and clamp logic.
            self._reposition(self._anchor)

    def show_anchored(self, anchor: QWidget) -> None:
        """Shows the popover above `anchor`, left-aligned to it and clamped to the available screen area."""
        self._anchor = anchor
        self._reposition(anchor)
        self.show()
        self.raise_()

    def _reposition(self, anchor: QWidget) -> None:
        """Resizes to the current contents and moves above (or below) `anchor`, clamped to the screen."""
        self.adjustSize()
        size = self.sizeHint().expandedTo(self.minimumSizeHint())
        width = max(self.width(), size.width())
        height = max(self.height(), size.height())
        top_left = anchor.mapToGlobal(QPoint(0, 0))
        x = top_left.x()
        y = top_left.y() - height - _ANCHOR_GAP

        screen = anchor.screen() if hasattr(anchor, "screen") else None
        if screen is not None:
            avail = screen.availableGeometry()
            if y < avail.top():
                y = top_left.y() + anchor.height() + _ANCHOR_GAP
            x = max(avail.left(), min(x, avail.right() - width + 1))
            y = max(avail.top(), min(y, avail.bottom() - height + 1))
        self.move(x, y)

    def hideEvent(self, event) -> None:
        # Qt.Popup closes itself on the press that lands on the anchor button; the owner uses this
        # timestamp so that same click does not immediately reopen it.
        self.last_hidden_at = time.monotonic()
        super().hideEvent(event)

    def refresh_theme(self) -> None:
        self.setStyleSheet(
            f"QFrame#settingsPopover {{ background-color: {PALETTE['bg_popup']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 14px; }}"
        )
        self.lbl_status_icon.setStyleSheet("background: transparent; border: none;")
        self.lbl_hw_title.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 13px; font-weight: bold; "
            f"color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        self.lbl_hw_subtitle.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; "
            f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        self.lbl_footnote.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 10px; "
            f"color: {PALETTE['text_dim']}; background: transparent; border: none;"
        )
        for w in self._theme_widgets:
            w.refresh_theme()
        self._apply_status_visuals()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _apply_status_visuals(self) -> None:
        desc = describe_driver_status(self._hw_status, self._drv_info)
        self.lbl_status_icon.setPixmap(self._pix.get(desc["icon"], QPixmap()))
        self.lbl_hw_title.setText(desc["title"])
        self.lbl_hw_subtitle.setText(desc["subtitle"])
        self.pill_hardware.set_tone(*desc["hw_pill"])
        self.pill_driver.set_tone(*desc["drv_pill"])
        if self.row_driver.lbl_subtitle is not None:
            self.row_driver.lbl_subtitle.setText(desc["detail"])
        if self.row_firmware.lbl_subtitle is not None:
            self.row_firmware.lbl_subtitle.setText(desc["firmware"])


__all__ = ["SettingsPopover", "describe_driver_status"]
