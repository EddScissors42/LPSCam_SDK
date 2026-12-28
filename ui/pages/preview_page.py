"""
Embedded Live Camera Preview Page for LPSCam SDK (Qt 6).
Streams live PlayStation 4 Camera BGR frames directly inside the Qt window via WinUSB,
with live switching of eye (Right / Left / Stereo SBS), resolution/FPS, orientation,
mirror, and front camera LED (0x2706).
"""
from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lpscam_sdk.constants import EYE_BOTH_SBS, EYE_LEFT, EYE_RIGHT
from ui.theme import PALETTE
from ui.widgets import (
    CameraPreviewCanvas,
    CardSectionHeader,
    SegmentedControl,
    SettingRow,
    StatusPill,
    ToggleSwitch,
)

PREVIEW_PRESETS: list[tuple[str, int, int, int]] = [
    ("1280x800 @ 60 FPS", 1280, 800, 60),
    ("1280x800 @ 30 FPS", 1280, 800, 30),
    ("640x400 @ 60 FPS", 640, 400, 60),
    ("640x400 @ 30 FPS", 640, 400, 30),
    ("640x400 @ 120 FPS", 640, 400, 120),
]

EYE_OPTIONS: list[tuple[str, str]] = [
    ("Right", EYE_RIGHT),
    ("Left", EYE_LEFT),
    ("Stereo SBS", EYE_BOTH_SBS),
]

ORIENT_OPTIONS: list[int] = [0, 90, 180, 270]


def transform_preview_frame(
    frame_bgr: np.ndarray,
    *,
    mirror: bool = True,
    orientation_deg: int = 0,
) -> np.ndarray:
    """Applies orientation rotation and optional horizontal mirror for display preview."""
    out = frame_bgr
    deg = int(orientation_deg) % 360
    if deg == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif deg == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif deg == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if mirror:
        out = cv2.flip(out, 1)
    return out


class PreviewPage(QWidget):
    """Page 1: Embedded PlayStation 4 Camera Live Preview & Stream Controls."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        on_toggle_preview: Optional[Callable[[], None]] = None,
        on_preset_changed: Optional[Callable[[int, int, int], None]] = None,
        on_eye_changed: Optional[Callable[[str], None]] = None,
        on_led_toggled: Optional[Callable[[bool], None]] = None,
        on_open_driver_page: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent)
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body

        self._on_toggle_preview = on_toggle_preview
        self._on_preset_changed = on_preset_changed
        self._on_eye_changed = on_eye_changed
        self._on_led_toggled = on_led_toggled
        self._on_open_driver_page = on_open_driver_page

        self._streaming = False
        self._hw_state = "DISCONNECTED"
        self._theme_widgets = []

        self._build_ui()
        self.refresh_theme()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 4, 0)
        layout.setSpacing(10)

        # Compact Header Row
        hdr = QHBoxLayout()
        hdr.setContentsMargins(2, 0, 2, 0)
        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        self.lbl_title = QLabel("Camera Preview", self)
        self.lbl_sub = QLabel(
            "Live WinUSB video stream directly from the PlayStation 4 Camera.",
            self,
        )
        title_col.addWidget(self.lbl_title)
        title_col.addWidget(self.lbl_sub)
        hdr.addLayout(title_col, stretch=1)

        self.pill_stream = StatusPill("Idle", "neutral", self.font_heading, self)
        self._theme_widgets.append(self.pill_stream)
        hdr.addWidget(self.pill_stream, alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(hdr)

        # Embedded Live Preview Canvas
        self.canvas = CameraPreviewCanvas(self.font_heading, self.font_body, self)
        self._theme_widgets.append(self.canvas)
        layout.addWidget(self.canvas, stretch=1)

        # Controls Card
        self.controls_card = QFrame(self)
        self.controls_card.setProperty("class", "card")
        ctrl_lay = QVBoxLayout(self.controls_card)
        ctrl_lay.setContentsMargins(0, 0, 0, 4)
        ctrl_lay.setSpacing(0)

        hdr_ctrl = CardSectionHeader(
            "Stream Options",
            "Switch resolution, stereo lens, orientation, mirror, and camera LED live",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.controls_card,
        )
        self._theme_widgets.append(hdr_ctrl)
        ctrl_lay.addWidget(hdr_ctrl)

        row_stream = SettingRow(
            "Video Mode & Eye",
            "OV580 native YUY2 geometry and optical lens selection",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.controls_card,
        )
        self.cb_preset = QComboBox(row_stream)
        for label, _w, _h, _fps in PREVIEW_PRESETS:
            self.cb_preset.addItem(label)
        self.cb_preset.setMinimumWidth(162)
        self.cb_preset.currentIndexChanged.connect(self._handle_preset_index_changed)
        row_stream.control_layout.addWidget(self.cb_preset)

        self.seg_eye = SegmentedControl(
            [lbl for lbl, _ in EYE_OPTIONS],
            tooltips=["Right lens (default)", "Left lens", "Both lenses side-by-side"],
            font_heading=self.font_heading,
            parent=row_stream,
        )
        self.seg_eye.indexChanged.connect(self._handle_eye_index_changed)
        row_stream.control_layout.addWidget(self.seg_eye)
        self._theme_widgets.extend([row_stream, self.seg_eye])
        ctrl_lay.addWidget(row_stream)

        row_display = SettingRow(
            "Display & Hardware",
            "Preview orientation, horizontal mirror, and front camera LED",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.controls_card,
        )
        self.seg_orient = SegmentedControl(
            [f"{d}°" for d in ORIENT_OPTIONS],
            font_heading=self.font_heading,
            parent=row_display,
        )
        row_display.control_layout.addWidget(self.seg_orient)

        self.lbl_mirror_tag = QLabel("Mirror", row_display)
        self.chk_mirror = ToggleSwitch("", row_display)
        self.chk_mirror.setChecked(True)
        row_display.control_layout.addSpacing(8)
        row_display.control_layout.addWidget(self.lbl_mirror_tag)
        row_display.control_layout.addWidget(self.chk_mirror)

        self.lbl_led_tag = QLabel("LED", row_display)
        self.chk_led = ToggleSwitch("", row_display)
        self.chk_led.setChecked(True)
        self.chk_led.setEnabled(False)
        self.chk_led.toggled.connect(self._handle_led_toggled)
        row_display.control_layout.addSpacing(8)
        row_display.control_layout.addWidget(self.lbl_led_tag)
        row_display.control_layout.addWidget(self.chk_led)

        self._theme_widgets.extend([row_display, self.seg_orient, self.chk_mirror, self.chk_led])
        ctrl_lay.addWidget(row_display)
        layout.addWidget(self.controls_card)

        # Bottom CTA Row
        cta_row = QHBoxLayout()
        cta_row.setSpacing(10)
        self.btn_toggle_preview = QPushButton("START PREVIEW", self)
        self.btn_toggle_preview.setProperty("class", "btn_cta")
        self.btn_toggle_preview.setFixedHeight(46)
        self.btn_toggle_preview.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_toggle_preview is not None:
            self.btn_toggle_preview.clicked.connect(self._on_toggle_preview)
        cta_row.addWidget(self.btn_toggle_preview, stretch=1)

        self.btn_go_driver = QPushButton("Open Driver Setup", self)
        self.btn_go_driver.setProperty("class", "btn_secondary")
        self.btn_go_driver.setFixedHeight(46)
        self.btn_go_driver.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_open_driver_page is not None:
            self.btn_go_driver.clicked.connect(self._on_open_driver_page)
        self.btn_go_driver.setVisible(False)
        cta_row.addWidget(self.btn_go_driver)
        layout.addLayout(cta_row)

    def current_preset(self) -> tuple[int, int, int]:
        idx = max(0, min(self.cb_preset.currentIndex(), len(PREVIEW_PRESETS) - 1))
        _, w, h, fps = PREVIEW_PRESETS[idx]
        return w, h, fps

    def current_eye(self) -> str:
        idx = max(0, min(self.seg_eye.currentIndex(), len(EYE_OPTIONS) - 1))
        return EYE_OPTIONS[idx][1]

    def current_orientation_deg(self) -> int:
        idx = max(0, min(self.seg_orient.currentIndex(), len(ORIENT_OPTIONS) - 1))
        return ORIENT_OPTIONS[idx]

    def is_mirror_enabled(self) -> bool:
        return bool(self.chk_mirror.isChecked())

    def _handle_preset_index_changed(self, idx: int) -> None:
        if 0 <= idx < len(PREVIEW_PRESETS) and self._on_preset_changed is not None:
            _, w, h, fps = PREVIEW_PRESETS[idx]
            self._on_preset_changed(w, h, fps)

    def _handle_eye_index_changed(self, idx: int) -> None:
        if 0 <= idx < len(EYE_OPTIONS) and self._on_eye_changed is not None:
            self._on_eye_changed(EYE_OPTIONS[idx][1])

    def _handle_led_toggled(self, checked: bool) -> None:
        if self._streaming and self._on_led_toggled is not None:
            self._on_led_toggled(bool(checked))

    def set_hardware_state(self, state: str) -> None:
        self._hw_state = str(state or "DISCONNECTED")
        self._sync_controls_state()

    def set_streaming_state(self, streaming: bool, status_text: str = "") -> None:
        self._streaming = bool(streaming)
        self.chk_led.setEnabled(self._streaming)
        if self._streaming:
            self.btn_toggle_preview.setText("STOP PREVIEW")
            self.btn_toggle_preview.setProperty("class", "btn_danger")
            self.pill_stream.set_tone("ok", status_text or "Streaming")
        else:
            self.btn_toggle_preview.setText("START PREVIEW")
            self.btn_toggle_preview.setProperty("class", "btn_cta")
            self.pill_stream.set_tone("neutral", status_text or "Idle")
        self.btn_toggle_preview.style().unpolish(self.btn_toggle_preview)
        self.btn_toggle_preview.style().polish(self.btn_toggle_preview)
        self._sync_controls_state()

    def _sync_controls_state(self) -> None:
        if self._streaming:
            self.btn_toggle_preview.setEnabled(True)
            self.btn_go_driver.setVisible(False)
            return

        ready = self._hw_state in ("READY", "BOOTLOADER_UPLOADING")
        self.btn_toggle_preview.setEnabled(ready)
        self.btn_go_driver.setVisible(self._hw_state == "DRIVER_MISSING")
        if self._hw_state == "DRIVER_MISSING":
            self.canvas.clear_frame(
                "WinUSB Driver Not Installed",
                "Open Driver & Firmware to install the WinUSB driver before starting the preview.",
            )
        elif self._hw_state == "DISCONNECTED":
            self.canvas.clear_frame(
                "PlayStation 4 Camera Disconnected",
                "Connect the PlayStation 4 Camera to a USB 3.0 port to enable Live Preview.",
            )
        elif self._hw_state == "BOOTLOADER_UPLOADING":
            self.canvas.clear_frame(
                "Camera in Bootloader Mode (0580)",
                "Click Start Preview to upload OV580 firmware automatically and begin streaming.",
            )
        else:
            self.canvas.clear_frame(
                "Camera Ready",
                "Click Start Preview below to view the live PlayStation 4 Camera video feed.",
            )

    def refresh_theme(self) -> None:
        self.lbl_title.setStyleSheet(
            f"font-family: '{self.font_title}'; font-size: 22px; font-weight: 600; "
            f"color: {PALETTE['ps_blue']}; background: transparent; border: none;"
        )
        self.lbl_sub.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 12px; "
            f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        tag_css = (
            f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; "
            f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        self.lbl_mirror_tag.setStyleSheet(tag_css)
        self.lbl_led_tag.setStyleSheet(tag_css)
        for w in self._theme_widgets:
            w.refresh_theme()


__all__ = ["EYE_OPTIONS", "ORIENT_OPTIONS", "PREVIEW_PRESETS", "PreviewPage", "transform_preview_frame"]
