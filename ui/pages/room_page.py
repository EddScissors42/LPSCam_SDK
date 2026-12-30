"""
Room Setup page of LPSCam Preview: where to stand. A top-down map in metres with the good spot, every tracked player and
one advice at a time (too close, feet out of the picture, low light, ...). Runs body tracking only while it is open.
"""
from __future__ import annotations

import time
from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from lpscam_sdk.diagnostics import MIN_LUMA_OK
from ui.room_view import AdviceHold, RoomMapWidget, room_advice
from ui.theme import PALETTE
from ui.widgets import DRIVER_MISSING_TEXT, SettingRow, StatusPill


class RoomPage(QWidget):
    """Live placement guide. Shares the body tracking session of the main window (same state calls as BodyPage)."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        on_retry: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent)
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body
        self._luma: Optional[float] = None
        self._hold = AdviceHold()
        self._idle = True
        self._driver_missing = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 4, 0)
        layout.setSpacing(10)
        hdr = QHBoxLayout()
        hdr.setContentsMargins(2, 0, 2, 0)
        col = QVBoxLayout()
        col.setSpacing(1)
        self.lbl_title = QLabel("Room Setup", self)
        self.lbl_sub = QLabel("Shows where to stand so the camera sees your whole body.", self)
        col.addWidget(self.lbl_title)
        col.addWidget(self.lbl_sub)
        hdr.addLayout(col, stretch=1)
        self.btn_retry = QPushButton("Retry", self)
        self.btn_retry.setProperty("class", "btn_secondary")
        self.btn_retry.setFixedHeight(30)
        self.btn_retry.setCursor(Qt.CursorShape.PointingHandCursor)
        if on_retry is not None:
            self.btn_retry.clicked.connect(on_retry)
        self.btn_retry.setVisible(False)
        hdr.addWidget(self.btn_retry, alignment=Qt.AlignmentFlag.AlignVCenter)
        self.pill_state = StatusPill("Idle", "neutral", self.font_heading, self)
        hdr.addWidget(self.pill_state, alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(hdr)

        self.map = RoomMapWidget(self.font_heading, self)
        layout.addWidget(self.map, stretch=1)

        self.card = QFrame(self)
        self.card.setProperty("class", "card")
        card_lay = QVBoxLayout(self.card)
        card_lay.setContentsMargins(0, 2, 0, 2)
        card_lay.setSpacing(0)
        self.lbl_advice = QLabel("", self.card)
        self.lbl_advice.setWordWrap(True)
        self.lbl_advice.setContentsMargins(16, 10, 16, 6)
        card_lay.addWidget(self.lbl_advice)
        self.row = SettingRow(
            "Live Reading",
            "Distance to the camera. Stereo is measured with both lenses; Monocular is an estimate.",
            font_heading=self.font_heading, font_body=self.font_body, show_divider=False, parent=self.card,
        )
        self.pill_players = StatusPill("Nobody in view", "neutral", self.font_heading, self.row)
        self.pill_light = StatusPill("Light: --", "neutral", self.font_heading, self.row)
        self.row.control_layout.addWidget(self.pill_players)
        self.row.control_layout.addWidget(self.pill_light)
        card_lay.addWidget(self.row)
        layout.addWidget(self.card)

        self._theme_widgets = [self.pill_state, self.row, self.pill_players, self.pill_light]
        self.set_active_state(False)
        self.refresh_theme()

    # -------------------------------------------------------- tracking state
    def set_starting_state(self, message: str = "Loading body tracking...") -> None:
        self._idle = False
        self.btn_retry.setVisible(False)
        self.pill_state.set_tone("warn", "Starting...")
        self._clear_reading()
        self.map.set_message("Starting Body Tracking...", message)

    def set_active_state(self, active: bool, error_text: str = "") -> None:
        self._idle = not active and not error_text
        self.btn_retry.setVisible(bool(error_text) and not active)
        self._clear_reading()
        if active:
            self.pill_state.set_tone("ok", "Active")
            self.map.set_bodies((), time.monotonic())
            self._show_advice(self._hold.current)
        elif error_text:
            self.pill_state.set_tone("err", "Unavailable")
            self.map.set_message("Room Setup Unavailable", error_text)
        else:
            self.pill_state.set_tone("neutral", "Idle")
            if self._driver_missing:
                self.map.set_message(*DRIVER_MISSING_TEXT)
            else:
                self.map.set_message("Room Setup", "Connect your PlayStation 4 Camera to start.")

    def set_hardware_state(self, state: str) -> None:
        missing = state == "DRIVER_MISSING"
        if missing != self._driver_missing:
            self._driver_missing = missing
            if self._idle:
                self.set_active_state(False)

    def _clear_reading(self) -> None:
        self._hold = AdviceHold()
        self._luma = None
        self.lbl_advice.setText("")
        self.pill_players.set_tone("neutral", "Nobody in view")
        self.pill_light.set_tone("neutral", "Light: --")

    # ----------------------------------------------------------- live update
    def set_luma(self, luma: float) -> None:
        self._luma = float(luma)
        ok = self._luma >= MIN_LUMA_OK
        self.pill_light.set_tone("ok" if ok else "warn", "Light: OK" if ok else "Light: Low")

    def update_bodies(self, body_frame: dict, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        bodies = sorted(body_frame.get("bodies") or [], key=lambda b: int(b.get("slot", 0)))
        self.map.set_bodies(bodies, now)
        self._show_advice(self._hold.update(room_advice(bodies, self._luma), now))
        if not bodies:
            self.pill_players.set_tone("neutral", "Nobody in view")
            return
        several = len(bodies) > 1
        parts = []
        for b in bodies:
            source = "Stereo" if b.get("depth_source") == "Stereo" else "Monocular"
            name = f"P{int(b.get('slot', 0)) + 1} " if several else ""
            parts.append(f"{name}{float(b.get('depth_m') or 0.0):.2f} m {source}")
        stereo = all(b.get("depth_source") == "Stereo" for b in bodies)
        self.pill_players.set_tone("ok" if stereo else "neutral", " · ".join(parts))

    def _show_advice(self, advice) -> None:
        if self.lbl_advice.text() == advice.text:
            return
        color = {"ok": "status_ok", "warn": "status_warn", "err": "status_err"}.get(advice.tone, "text_main")
        self.lbl_advice.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 16px; font-weight: 700; color: {PALETTE[color]}; "
            "background: transparent; border: none;")
        self.lbl_advice.setText(advice.text)

    def refresh_theme(self) -> None:
        self.lbl_title.setStyleSheet(
            f"font-family: '{self.font_title}'; font-size: 22px; font-weight: 600; "
            f"color: {PALETTE['ps_blue']}; background: transparent; border: none;")
        self.lbl_sub.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 12px; "
            f"color: {PALETTE['text_muted']}; background: transparent; border: none;")
        for w in self._theme_widgets:
            w.refresh_theme()


__all__ = ["RoomPage"]
