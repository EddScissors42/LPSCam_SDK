"""
Inspector panel of the Body Tracking page: live charts of the last 10 seconds and the 25 joints of one player, as a
game reads them. Every chart shows one series only (the chosen player, or the whole frame).
"""
from __future__ import annotations

from collections import deque
import math
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ui.theme import PALETTE
from ui.widgets import SegmentedControl

HISTORY_S = 10.0
TABLE_PERIOD_S = 0.2
MAX_PLAYERS = 4
SEQ_PER_FRAME = 2  # seqlock counter of LPSCamService: +2 per published frame

JOINT_NAMES = (
    "SpineBase", "SpineMid", "Neck", "Head", "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft", "ShoulderRight",
    "ElbowRight", "WristRight", "HandRight", "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft", "HipRight", "KneeRight",
    "AnkleRight", "FootRight", "SpineShoulder", "HandTipLeft", "ThumbLeft", "HandTipRight", "ThumbRight",
)
STATE_NAMES = {0: "NotTracked", 1: "Inferred", 2: "Tracked"}
_COLUMNS = ("Joint", "X", "Y", "Z", "Conf.", "State")


class Sparkline(QFrame):
    """One measure over the last 10 s: name, current value and a thin line. Hover to read a past value."""

    def __init__(self, title: str, unit: str, *, fixed_max: Optional[float] = None, min_span: float = 1.0,
                 decimals: int = 1, font: str = "", parent=None):
        super().__init__(parent)
        self.title, self.unit = title, unit
        self._fixed_max, self._min_span, self._decimals = fixed_max, float(min_span), decimals
        self._font = font or "Segoe UI"
        self.points: deque[tuple[float, float]] = deque(maxlen=1200)
        self._now = 0.0
        self._hover_x: Optional[float] = None
        self.setMouseTracking(True)
        self.setMinimumSize(108, 52)

    def add(self, now: float, value: Optional[float]) -> None:
        """None leaves a gap (no player, no inference)."""
        self._now = now
        self.points.append((now, math.nan if value is None else float(value)))
        while self.points and now - self.points[0][0] > HISTORY_S:
            self.points.popleft()
        self.update()

    def clear(self) -> None:
        self.points.clear()
        self.update()

    def top(self) -> float:
        """Upper end of the scale (it always starts at 0)."""
        if self._fixed_max is not None:
            return self._fixed_max
        peak = max((v for _t, v in self.points if v == v), default=0.0)
        return max(self._min_span, peak * 1.1)

    def text(self, value: float) -> str:
        return "--" if value != value else f"{value:.{self._decimals}f}{self.unit}"

    def mouseMoveEvent(self, event) -> None:
        self._hover_x = float(event.position().x())
        self.update()

    def leaveEvent(self, event) -> None:
        self._hover_x = None
        self.update()
        super().leaveEvent(event)

    def _write(self, p: QPainter, rect: QRectF, text: str, color: str, *, bold: bool, right: bool) -> None:
        font = QFont(self._font)
        font.setPixelSize(10)
        font.setBold(bold)
        p.setFont(font)
        p.setPen(QColor(color))
        side = Qt.AlignmentFlag.AlignRight if right else Qt.AlignmentFlag.AlignLeft
        if not right:
            text = p.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, int(rect.width()))
        p.drawText(rect, side | Qt.AlignmentFlag.AlignVCenter, text)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        head = QRectF(2, 0, self.width() - 4, 14)
        plot = QRectF(2, 17, self.width() - 4, self.height() - 20)
        top = self.top()

        def at(t: float, v: float) -> QPointF:
            x = plot.right() - (self._now - t) / HISTORY_S * plot.width()
            return QPointF(x, plot.bottom() - min(1.0, max(0.0, v / top)) * plot.height())

        p.setPen(QPen(QColor(PALETTE["border_subtle"]), 1.0))
        p.drawLine(plot.bottomLeft(), plot.bottomRight())
        shown = self.points[-1][1] if self.points else math.nan
        marker: Optional[QPointF] = None
        suffix = ""
        if self._hover_x is not None and self.points:
            t = self._now - (plot.right() - self._hover_x) / max(1.0, plot.width()) * HISTORY_S
            when, shown = min(self.points, key=lambda q: abs(q[0] - t))
            suffix = f" · {self._now - when:.1f} s ago"
            if shown == shown:
                marker = at(when, shown)
        p.setPen(QPen(QColor(PALETTE["ps_blue"]), 1.6))
        run: list[QPointF] = []
        for t, v in self.points:
            if v == v:
                run.append(at(t, v))
            elif run:
                p.drawPolyline(QPolygonF(run))
                run = []
        if run:
            p.drawPolyline(QPolygonF(run))
        if marker is not None:
            p.setBrush(QColor(PALETTE["ps_blue"]))
            p.setPen(QPen(QColor(PALETTE["bg_card"]), 2.0))
            p.drawEllipse(marker, 4.0, 4.0)
        value = self.text(shown) + suffix
        self._write(p, head, value, PALETTE["text_main"], bold=True, right=True)
        used = p.fontMetrics().horizontalAdvance(value)
        self._write(p, QRectF(head.left(), head.top(), max(0.0, head.width() - used - 6), head.height()), self.title,
                    PALETTE["text_muted"], bold=False, right=False)
        p.end()


class BodyInspector(QFrame):
    """Charts on the left, joint table on the right, for the chosen player."""

    def __init__(self, font_heading: str = "", font_body: str = "", parent=None):
        super().__init__(parent)
        self._font_heading, self._font_body = font_heading, font_body
        self.setProperty("class", "card")
        self._player = 0
        self._last_body: Optional[tuple[int, int]] = None  # seq, timestamp_us
        self._next_table_t = 0.0

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(14)
        left = QGridLayout()
        left.setHorizontalSpacing(14)
        left.setVerticalSpacing(6)
        self.charts: dict[str, Sparkline] = {
            "energy_norm": Sparkline("Energy", "%", fixed_max=100.0, decimals=0, font=font_heading, parent=self),
            "energy_raw": Sparkline("Raw, rad/s", "", min_span=1.0, decimals=2, font=font_heading, parent=self),
            "inference_ms": Sparkline("AI time", " ms", min_span=33.0, font=font_heading, parent=self),
            "rate_hz": Sparkline("Bodies/s", "", min_span=36.0, font=font_heading, parent=self),
            "interval_ms": Sparkline("Interval", " ms", min_span=66.0, font=font_heading, parent=self),
        }
        self.charts["interval_ms"].setToolTip("Time between two bodies published by LPSCamService")
        self.charts["energy_raw"].setToolTip("Speed the energy comes from, before it is turned into a percentage")
        for i, chart in enumerate(self.charts.values()):
            left.addWidget(chart, i // 2, i % 2)
        self.lbl_note = QLabel("Joints are scaled to a 1.75 m dancer: bone lengths are not your real ones.", self)
        self.lbl_note.setWordWrap(True)
        left.addWidget(self.lbl_note, 2, 1)
        lay.addLayout(left, stretch=1)

        right = QVBoxLayout()
        right.setSpacing(6)
        self.seg_player = SegmentedControl([f"P{i + 1}" for i in range(MAX_PLAYERS)], font_heading=font_heading, parent=self)
        self.seg_player.indexChanged.connect(self._on_player)
        right.addWidget(self.seg_player, alignment=Qt.AlignmentFlag.AlignRight)
        self.table = QTableWidget(len(JOINT_NAMES), len(_COLUMNS), self)
        self.table.setHorizontalHeaderLabels(_COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(20)
        self.table.verticalHeader().setMinimumSectionSize(18)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.setShowGrid(False)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col, width in ((1, 38), (2, 38), (3, 38), (4, 38), (5, 66)):
            self.table.setColumnWidth(col, width)
        for row, name in enumerate(JOINT_NAMES):
            for col in range(len(_COLUMNS)):
                item = QTableWidgetItem(name if col == 0 else "")
                if col in (1, 2, 3, 4):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(row, col, item)
        right.addWidget(self.table, stretch=1)
        self.table.setMinimumWidth(312)  # room for "ShoulderRight" in the smallest window
        lay.addLayout(right)
        self.setMinimumHeight(232)
        self.refresh_theme()

    def player(self) -> int:
        return self._player

    def _on_player(self, index: int) -> None:
        self._player = int(index)
        self.charts["energy_norm"].clear()
        self.charts["energy_raw"].clear()
        self._next_table_t = 0.0

    def reset(self) -> None:
        for chart in self.charts.values():
            chart.clear()
        self._last_body = None
        self._next_table_t = 0.0
        self._fill_table(None)

    def add_body_frame(self, body_frame: dict, now: float) -> None:
        """One frame of read_body_frame()."""
        seq, ts = int(body_frame.get("seq") or 0), int(body_frame.get("timestamp_us") or 0)
        interval: Optional[float] = None
        if self._last_body is not None:
            frames = (seq - self._last_body[0]) / SEQ_PER_FRAME
            if frames >= 1.0 and ts > self._last_body[1]:
                interval = (ts - self._last_body[1]) / 1000.0 / frames  # a frame this window skipped is not a stall
        self._last_body = (seq, ts)
        body = next((b for b in body_frame.get("bodies") or () if int(b.get("slot", 0)) == self._player), None)
        self.charts["energy_norm"].add(now, None if body is None else 100.0 * float(body["energy_norm"]))
        self.charts["energy_raw"].add(now, None if body is None else float(body["energy_raw"]))
        ms = float(body_frame.get("inference_ms") or 0.0)
        self.charts["inference_ms"].add(now, ms if ms > 0.0 else None)
        intervals = self.charts["interval_ms"]
        intervals.add(now, interval)
        recent = [v for t, v in intervals.points if now - t <= 1.0 and v == v]
        self.charts["rate_hz"].add(now, 1000.0 * len(recent) / sum(recent) if recent else None)

    def set_kinect_frame(self, kinect_frame: Optional[dict], now: float) -> None:
        if now >= self._next_table_t:
            self._next_table_t = now + TABLE_PERIOD_S
            bodies = (kinect_frame or {}).get("bodies") or ()
            self._fill_table(next((b for b in bodies if int(b["slot"]) == self._player), None))

    def _fill_table(self, body: Optional[dict]) -> None:
        colors = {2: PALETTE["status_ok"], 1: PALETTE["status_warn"], 0: PALETTE["text_dim"]}
        self.table.setUpdatesEnabled(False)
        for row in range(len(JOINT_NAMES)):
            if body is None:
                values, state = ("--",) * 4 + ("",), 0
            else:
                x, y, z = (float(v) for v in body["joints"][row])
                state = int(body["tracking_state"][row])
                values = (f"{x:.2f}", f"{y:.2f}", f"{z:.2f}", f"{float(body['confidence'][row]):.2f}", STATE_NAMES.get(state, "?"))
            for col, text in enumerate(values, start=1):
                item = self.table.item(row, col)
                if item.text() != text:
                    item.setText(text)
            self.table.item(row, 5).setForeground(QColor(colors.get(state, PALETTE["text_dim"])))
        self.table.setUpdatesEnabled(True)

    def refresh_theme(self) -> None:
        self.lbl_note.setStyleSheet(
            f"font-family: '{self._font_body}'; font-size: 10px; color: {PALETTE['text_muted']}; "
            "background: transparent; border: none;")
        self.table.setStyleSheet(
            f"QTableWidget {{ background: transparent; border: none; font-family: '{self._font_body}'; font-size: 11px; "
            f"color: {PALETTE['text_main']}; }}"
            f"QHeaderView::section {{ background: transparent; border: none; border-bottom: 1px solid "
            f"{PALETTE['border_subtle']}; font-family: '{self._font_heading}'; font-size: 10px; "
            f"color: {PALETTE['text_muted']}; padding: 2px 4px; }}")
        self.seg_player.refresh_theme()


__all__ = ["BodyInspector", "JOINT_NAMES", "Sparkline"]
