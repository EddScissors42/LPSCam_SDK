"""
Diagnostics page of LPSCam Preview: one-click check of the driver, firmware, USB port, services, AI runtime and live
stream (lpscam_sdk/diagnostics.py), with a report to paste into an issue. Read-only: problems are explained, never
fixed from here (LPSCam SDK Setup does that).

The quick checks run when the page opens and leave the camera off. "Run Full Check" also turns the camera on for about
10 seconds with a session of its own; the main window has released its stream by then.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Optional

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from lpscam_sdk import create_camera_backend
from lpscam_sdk import diagnostics as diag
from ui.theme import PALETTE
from ui.widgets import CardSectionHeader, StatusPill
from version import WINDOW_TITLE

_PILLS = {
    diag.OK: ("ok", "OK"),
    diag.WARN: ("warn", "Attention"),
    diag.FAIL: ("err", "Problem"),
    diag.INFO: ("neutral", "Info"),
    diag.SKIP: ("neutral", "Skipped"),
}
_SUMMARY = {
    diag.OK: ("ok", "Everything looks good"),
    diag.WARN: ("warn", "Works, with warnings"),
    diag.FAIL: ("err", "Problems found"),
}


class CheckRow(QFrame):
    """One check: title, what was found, what to do about it, and a status pill."""

    def __init__(self, check: diag.Check, font_heading: str, font_body: str, *, divider: bool, parent=None):
        super().__init__(parent)
        self.check = check
        self._fonts = (font_heading, font_body)
        self._has_divider = divider
        self.setObjectName("checkRow")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 9, 16, 9)
        lay.setSpacing(14)
        col = QVBoxLayout()
        col.setSpacing(2)
        self.lbl_title = QLabel(check.title, self)
        self.lbl_detail = QLabel(check.detail, self)
        self.lbl_detail.setWordWrap(True)
        col.addWidget(self.lbl_title)
        col.addWidget(self.lbl_detail)
        self.lbl_hint: Optional[QLabel] = None
        if check.hint:
            self.lbl_hint = QLabel(check.hint, self)
            self.lbl_hint.setWordWrap(True)
            col.addWidget(self.lbl_hint)
        lay.addLayout(col, stretch=1)
        tone, text = _PILLS[check.status]
        self.pill = StatusPill(text, tone, font_heading, self)
        self.pill.setFixedWidth(84)
        lay.addWidget(self.pill, alignment=Qt.AlignmentFlag.AlignVCenter)
        self.refresh_theme()

    def refresh_theme(self) -> None:
        heading, body = self._fonts
        line = f"1px solid {PALETTE['border_subtle']}" if self._has_divider else "none"
        self.setStyleSheet(f"QFrame#checkRow {{ background: transparent; border: none; border-bottom: {line}; }}")
        plain = "background: transparent; border: none;"
        self.lbl_title.setStyleSheet(
            f"font-family: '{heading}'; font-size: 12px; font-weight: 600; color: {PALETTE['text_main']}; {plain}")
        self.lbl_detail.setStyleSheet(f"font-family: '{body}'; font-size: 11px; color: {PALETTE['text_muted']}; {plain}")
        if self.lbl_hint is not None:
            self.lbl_hint.setStyleSheet(
                f"font-family: '{body}'; font-size: 11px; font-weight: 600; color: {PALETTE['text_main']}; {plain}")
        self.pill.refresh_theme()


class DiagnosticsPage(QWidget):
    """Page with the check list, the full test and the report."""

    camera_released = Signal()  # the stream test closed its camera session
    back_requested = Signal()
    _quick_done = Signal(int, dict)
    _full_done = Signal(int, dict, object)
    _progress = Signal(int, float, str)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        backend_factory: Callable[..., object] = create_camera_backend,
        probe: Optional[Callable[[], dict]] = None,
        warmup_s: float = diag.STREAM_WARMUP_S,
        measure_s: float = diag.STREAM_MEASURE_S,
    ):
        super().__init__(parent)
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body
        self._backend_factory = backend_factory
        self._probe = probe or diag.collect_facts
        self.warmup_s = float(warmup_s)
        self.measure_s = float(measure_s)

        self._run_id = 0          # results of an older run are dropped
        self._mode = ""           # "", "quick" or "full"
        self._cancel = threading.Event()
        self._camera_busy = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._closing = False
        self.facts: dict = {}
        self.checks: list[diag.Check] = []
        self._rows: list[CheckRow] = []

        self._quick_done.connect(self._on_quick_done)
        self._full_at = -1e9  # when the last full check ended
        self._camera_state = ""   # what the window sees now (set_camera_state)
        self._checked_state = ""  # and what it was when the last run started
        self._full_done.connect(self._on_full_done)
        self._progress.connect(self._on_progress)
        self._build_ui()
        self.refresh_theme()

    # ------------------------------------------------------------------ layout
    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 4, 0)
        layout.setSpacing(10)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(2, 0, 2, 0)
        hdr.setSpacing(12)
        self.btn_back = QPushButton("<", self)  # shown while the sidebar is not (no camera, see ui/main_window.py)
        self.btn_back.setProperty("class", "btn_secondary")
        self.btn_back.setFixedSize(38, 38)
        self.btn_back.setToolTip("Back")
        self.btn_back.setAccessibleName("Back")
        self.btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_back.clicked.connect(self.back_requested)
        self.btn_back.hide()
        hdr.addWidget(self.btn_back, alignment=Qt.AlignmentFlag.AlignVCenter)
        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        self.lbl_title = QLabel("Diagnostics", self)
        self.lbl_sub = QLabel("Finds out why the camera or the tracking is not working.", self)
        title_col.addWidget(self.lbl_title)
        title_col.addWidget(self.lbl_sub)
        hdr.addLayout(title_col, stretch=1)
        self.pill_summary = StatusPill("Not checked", "neutral", self.font_heading, self)
        hdr.addWidget(self.pill_summary, alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(hdr)

        self.card = QFrame(self)
        self.card.setProperty("class", "card")
        card_lay = QVBoxLayout(self.card)
        card_lay.setContentsMargins(0, 0, 0, 6)
        card_lay.setSpacing(0)
        self.section = CardSectionHeader(
            "System Check",
            "The full check turns the camera and its light on for about 10 seconds. No image is saved.",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.card,
        )
        self.btn_copy = QPushButton("Copy Report", self.section)
        self.btn_copy.setProperty("class", "btn_secondary")
        self.btn_copy.setMinimumWidth(96)
        self.btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy.setEnabled(False)
        self.btn_copy.clicked.connect(self._copy_report)
        self.btn_run = QPushButton("Run Full Check", self.section)
        self.btn_run.setProperty("class", "btn_secondary")
        self.btn_run.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_run.setMinimumWidth(112)
        self.btn_run.clicked.connect(self._on_run_clicked)
        self.section.right_layout.addWidget(self.btn_copy)
        self.section.right_layout.addWidget(self.btn_run)
        card_lay.addWidget(self.section)

        self.progress = QProgressBar(self.card)
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(3)
        card_lay.addWidget(self.progress)

        self.scroll = QScrollArea(self.card)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list_host = QWidget(self.scroll)
        self.list_host.setObjectName("checkList")
        self.list_lay = QVBoxLayout(self.list_host)
        self.list_lay.setContentsMargins(0, 0, 0, 0)
        self.list_lay.setSpacing(0)
        self.list_lay.addStretch()
        self.scroll.setWidget(self.list_host)
        card_lay.addWidget(self.scroll, stretch=1)
        layout.addWidget(self.card, stretch=1)

    def _show_checks(self, checks: list[diag.Check]) -> None:
        self.checks = diag.problems_first(checks)
        self.scroll.verticalScrollBar().setValue(0)
        for row in self._rows:
            self.list_lay.removeWidget(row)
            row.hide()
            row.deleteLater()
        self._rows = []
        for i, check in enumerate(self.checks):
            row = CheckRow(check, self.font_heading, self.font_body, divider=i < len(self.checks) - 1, parent=self.list_host)
            self.list_lay.insertWidget(i, row)
            self._rows.append(row)
        self.btn_copy.setEnabled(bool(self.checks))
        self.pill_summary.set_tone(*_SUMMARY[diag.overall_status(self.checks)])

    # ------------------------------------------------------------------ running
    def is_camera_busy(self) -> bool:
        return self._camera_busy.is_set()

    def is_running(self) -> bool:
        return bool(self._mode)

    def enter(self) -> None:
        """Called when the page is opened: quick checks, camera off."""
        recent = time.monotonic() - self._full_at <= 300.0 and self._checked_state == self._camera_state
        if not self._mode and not recent:  # keeps the results of a recent full check
            self._start("quick")

    def set_camera_state(self, state: str, *, on_screen: bool) -> None:
        """
        The camera came, went or is ready now: a list from before that is wrong. With the page on the screen the quick
        checks run again at once, or when the full check that is running has ended (the window calls this on every probe).
        """
        self._camera_state = state
        if on_screen and self._mode != "full" and self._checked_state != state:
            self._start("quick")

    def set_camera_allowed(self, on: bool) -> None:
        """The camera button of the window: off also ends a full check, which has a camera session of its own."""
        if not on and self._mode == "full":
            self.cancel()
        self.btn_run.setEnabled(on)
        self.btn_run.setToolTip("" if on else "Turn the camera on to run the full check")

    def cancel(self) -> None:
        """Drops the current run. A stream test stops within some milliseconds and emits camera_released."""
        if self._mode:
            self._run_id += 1
            self._cancel.set()
            self._set_mode("")
            if self.checks:
                self.pill_summary.set_tone(*_SUMMARY[diag.overall_status(self.checks)])
            else:
                self.pill_summary.set_tone("neutral", "Not checked")

    def shutdown(self) -> None:
        self._closing = True
        self.cancel()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=0.5)

    def _on_run_clicked(self) -> None:
        if self._mode == "full":
            self.cancel()
        else:
            self.cancel()
            self._start("full")

    def _set_mode(self, mode: str) -> None:
        self._mode = mode
        self.btn_run.setText("Cancel" if mode == "full" else "Run Full Check")
        self.progress.setValue(0)

    def _start(self, mode: str) -> None:
        if self._closing:
            return
        self._run_id += 1
        run_id = self._run_id
        self._checked_state = self._camera_state
        self._cancel = threading.Event()
        cancel = self._cancel
        previous = self._worker
        self._set_mode(mode)
        self.pill_summary.set_tone("neutral", "Checking...")

        def _emit(signal, *args) -> None:
            if not self._closing:
                try:
                    signal.emit(*args)
                except RuntimeError:
                    pass  # the window is gone

        def _work() -> None:
            if previous is not None and previous.is_alive():
                previous.join()  # one camera test at a time
            if cancel.is_set():
                return
            facts = self._probe()
            if mode == "quick" or cancel.is_set():
                _emit(self._quick_done, run_id, facts)
                return
            result = None
            if (facts.get("hardware") or {}).get("state") == "READY":
                self._camera_busy.set()
                try:
                    result = diag.run_stream_test(
                        self._backend_factory, cancel=cancel, warmup_s=self.warmup_s, measure_s=self.measure_s,
                        progress=lambda f, text: _emit(self._progress, run_id, f, text),
                    )
                finally:
                    self._camera_busy.clear()
                    _emit(self.camera_released)
            _emit(self._full_done, run_id, facts, result)

        self._worker = threading.Thread(target=_work, name="LPSCamDiagnostics", daemon=True)
        self._worker.start()

    @Slot(int, dict)
    def _on_quick_done(self, run_id: int, facts: dict) -> None:
        if run_id != self._run_id or self._closing:
            return
        self._set_mode("")
        self.facts = facts
        self._show_checks(diag.quick_checks(facts))

    @Slot(int, dict, object)
    def _on_full_done(self, run_id: int, facts: dict, result: object) -> None:
        if run_id != self._run_id or self._closing:
            return
        self._set_mode("")
        self.facts = facts
        if isinstance(result, diag.StreamResult):
            self._full_at = time.monotonic()
        live = diag.stream_checks(result) if isinstance(result, diag.StreamResult) else [
            diag.Check("video", "Live video", diag.SKIP, "Checked when the camera is ready.")]
        self._show_checks(diag.quick_checks(facts) + live)

    @Slot(int, float, str)
    def _on_progress(self, run_id: int, fraction: float, text: str) -> None:
        if run_id == self._run_id and self._mode == "full":
            self.progress.setValue(int(1000 * fraction))
            self.pill_summary.set_tone("neutral", text)

    # ------------------------------------------------------------------ report
    def report_text(self) -> str:
        return diag.build_report(self.facts, self.checks, app_version=WINDOW_TITLE)

    def _copy_report(self) -> None:
        QApplication.clipboard().setText(self.report_text())
        self.btn_copy.setText("Copied!")
        QTimer.singleShot(1500, self.btn_copy, lambda: self.btn_copy.setText("Copy Report"))

    def refresh_theme(self) -> None:
        self.lbl_title.setStyleSheet(
            f"font-family: '{self.font_title}'; font-size: 22px; font-weight: 600; "
            f"color: {PALETTE['ps_blue']}; background: transparent; border: none;")
        self.lbl_sub.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 12px; "
            f"color: {PALETTE['text_muted']}; background: transparent; border: none;")
        self.list_host.setStyleSheet("QWidget#checkList { background: transparent; }")
        self.btn_back.setStyleSheet("padding: 0px 0px 2px 0px; font-size: 16px; font-weight: 700;")
        self.progress.setStyleSheet(
            "QProgressBar { background: transparent; border: none; }"
            f"QProgressBar::chunk {{ background-color: {PALETTE['ps_blue']}; }}")
        for w in (self.pill_summary, self.section, *self._rows):
            w.refresh_theme()


__all__ = ["CheckRow", "DiagnosticsPage"]
