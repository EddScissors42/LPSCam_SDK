"""
Dedicated On-Demand ONNX Runtime Body Tracking Page for LPSCam Camera Viewer (Qt 6).
Automatically activates `LPSCam_EnableBodyTracking(True)` when entered and disables it
immediately when leaving the tab so AI/GPU usage is 0% outside this page.
"""
from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.theme import PALETTE
from ui.widgets import (
    CameraPreviewCanvas,
    CardSectionHeader,
    SettingRow,
    StatusPill,
    ToggleSwitch,
)

# Standard 33-landmark BlazePose skeleton connections
BODY_SKELETON_BONES: tuple[tuple[int, int], ...] = (
    # Torso
    (11, 12),
    (11, 23),
    (12, 24),
    (23, 24),
    # Left arm
    (11, 13),
    (13, 15),
    (15, 17),
    (15, 19),
    (15, 21),
    # Right arm
    (12, 14),
    (14, 16),
    (16, 18),
    (16, 20),
    (16, 22),
    # Left leg
    (23, 25),
    (25, 27),
    (27, 29),
    (27, 31),
    # Right leg
    (24, 26),
    (26, 28),
    (28, 30),
    (28, 32),
    # Neck / head anchors
    (0, 11),
    (0, 12),
)


def render_body_overlay(
    frame_bgr: np.ndarray,
    body_frame: Optional[dict],
    mask: Optional[np.ndarray] = None,
    *,
    show_skeleton: bool = True,
    show_silhouette: bool = True,
    mirror: bool = True,
) -> np.ndarray:
    """
    Draws the 320x240 silhouette mask and 33-landmark skeleton onto a BGR camera frame.
    Draws in raw unmirrored coordinates first and applies horizontal mirror at the end
    so mask and skeleton stay 100% aligned.
    """
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    if show_silhouette and mask is not None and mask.size > 0 and np.any(mask > 0):
        m_up = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        fg = m_up > 0
        # PlayStation Blue translucent silhouette tint + crisp neon contour
        tint = np.zeros_like(vis)
        tint[fg] = (230, 125, 20)  # BGR PlayStation Blue glow
        vis = cv2.addWeighted(vis, 0.78, tint, 0.22, 0)
        contours, _ = cv2.findContours((fg.astype(np.uint8) * 255), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(vis, contours, -1, (255, 210, 80), 2, cv2.LINE_AA)

    if show_skeleton and body_frame is not None:
        for body in body_frame.get("bodies", ()):
            lm = body.get("landmarks")
            if lm is None or lm.shape[0] < 33:
                continue
            for a, b in BODY_SKELETON_BONES:
                if lm[a, 3] > 0.35 and lm[b, 3] > 0.35:
                    p1 = (int(lm[a, 0] * w), int(lm[a, 1] * h))
                    p2 = (int(lm[b, 0] * w), int(lm[b, 1] * h))
                    cv2.line(vis, p1, p2, (255, 215, 65), 3, cv2.LINE_AA)
            for idx in range(33):
                if lm[idx, 3] > 0.35:
                    px, py = int(lm[idx, 0] * w), int(lm[idx, 1] * h)
                    cv2.circle(vis, (px, py), 5, (0, 82, 180), -1, cv2.LINE_AA)
                    cv2.circle(vis, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)

    if mirror:
        vis = cv2.flip(vis, 1)
    return vis


class BodyPage(QWidget):
    """Page 1: Dedicated On-Demand ONNX Runtime Body Tracking & Silhouette View."""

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
        self._on_retry = on_retry

        self._active = False
        self._starting = False
        self._error_text = ""
        self._theme_widgets = []

        self._build_ui()
        self.refresh_theme()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 4, 0)
        layout.setSpacing(10)

        # Header Row
        hdr = QHBoxLayout()
        hdr.setContentsMargins(2, 0, 2, 0)
        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        self.lbl_title = QLabel("Body Tracking", self)
        self.lbl_sub = QLabel(
            "On-demand ONNX Runtime skeleton & silhouette (runs only while this tab is open).",
            self,
        )
        title_col.addWidget(self.lbl_title)
        title_col.addWidget(self.lbl_sub)
        hdr.addLayout(title_col, stretch=1)

        self.btn_retry = QPushButton("Retry", self)
        self.btn_retry.setProperty("class", "btn_secondary")
        self.btn_retry.setFixedHeight(30)
        self.btn_retry.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_retry is not None:
            self.btn_retry.clicked.connect(self._on_retry)
        self.btn_retry.setVisible(False)
        hdr.addWidget(self.btn_retry, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.pill_provider = StatusPill("Idle", "neutral", self.font_heading, self)
        self._theme_widgets.append(self.pill_provider)
        hdr.addWidget(self.pill_provider, alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(hdr)

        # Live Body Tracking Canvas
        self.canvas = CameraPreviewCanvas(self.font_heading, self.font_body, self)
        self.canvas.clear_frame(
            "Body Tracking Ready",
            "Connect your PlayStation 4 Camera — ONNX Runtime body tracking starts automatically.",
        )
        self._theme_widgets.append(self.canvas)
        layout.addWidget(self.canvas, stretch=1)

        # Body Tracking Controls & Telemetry Card
        self.controls_card = QFrame(self)
        self.controls_card.setProperty("class", "card")
        ctrl_lay = QVBoxLayout(self.controls_card)
        ctrl_lay.setContentsMargins(0, 0, 0, 4)
        ctrl_lay.setSpacing(0)

        hdr_ctrl = CardSectionHeader(
            "Tracking Overlay & Readout",
            "Toggle skeleton or silhouette visualization and inspect live ONNX Runtime metrics",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.controls_card,
        )
        self._theme_widgets.append(hdr_ctrl)
        ctrl_lay.addWidget(hdr_ctrl)

        row_overlays = SettingRow(
            "Visualization",
            "Choose which overlays to draw on top of the live camera feed",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.controls_card,
        )
        self.lbl_skel_tag = QLabel("Skeleton", row_overlays)
        self.chk_skeleton = ToggleSwitch("", row_overlays)
        self.chk_skeleton.setChecked(True)
        row_overlays.control_layout.addWidget(self.lbl_skel_tag)
        row_overlays.control_layout.addWidget(self.chk_skeleton)

        self.lbl_sil_tag = QLabel("Silhouette", row_overlays)
        self.chk_silhouette = ToggleSwitch("", row_overlays)
        self.chk_silhouette.setChecked(True)
        row_overlays.control_layout.addSpacing(10)
        row_overlays.control_layout.addWidget(self.lbl_sil_tag)
        row_overlays.control_layout.addWidget(self.chk_silhouette)

        self.lbl_mirror_tag = QLabel("Mirror", row_overlays)
        self.chk_mirror = ToggleSwitch("", row_overlays)
        self.chk_mirror.setChecked(True)
        row_overlays.control_layout.addSpacing(10)
        row_overlays.control_layout.addWidget(self.lbl_mirror_tag)
        row_overlays.control_layout.addWidget(self.chk_mirror)
        self._theme_widgets.extend([row_overlays, self.chk_skeleton, self.chk_silhouette, self.chk_mirror])
        ctrl_lay.addWidget(row_overlays)

        row_metrics = SettingRow(
            "Live Telemetry",
            "Real-time body count, estimated distance, and motion energy",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.controls_card,
        )
        self.pill_bodies = StatusPill("Bodies: 0", "neutral", self.font_heading, row_metrics)
        self.pill_depth = StatusPill("Distance: --", "neutral", self.font_heading, row_metrics)
        self.pill_energy = StatusPill("Energy: 0%", "neutral", self.font_heading, row_metrics)
        row_metrics.control_layout.addWidget(self.pill_bodies)
        row_metrics.control_layout.addWidget(self.pill_depth)
        row_metrics.control_layout.addWidget(self.pill_energy)
        self._theme_widgets.extend([row_metrics, self.pill_bodies, self.pill_depth, self.pill_energy])
        ctrl_lay.addWidget(row_metrics)

        layout.addWidget(self.controls_card)

    def show_skeleton_enabled(self) -> bool:
        return bool(self.chk_skeleton.isChecked())

    def show_silhouette_enabled(self) -> bool:
        return bool(self.chk_silhouette.isChecked())

    def is_mirror_enabled(self) -> bool:
        return bool(self.chk_mirror.isChecked())

    def set_starting_state(self, message: str = "Loading ONNX Runtime body tracking...") -> None:
        self._starting = True
        self._active = False
        self._error_text = ""
        self.btn_retry.setVisible(False)
        self.pill_provider.set_tone("warn", "Loading ONNX...")
        self.canvas.clear_frame("Starting Body Tracking...", message)

    def set_active_state(self, active: bool, error_text: str = "") -> None:
        self._starting = False
        self._active = bool(active)
        self._error_text = str(error_text or "")
        if self._active:
            self.btn_retry.setVisible(False)
            self.pill_provider.set_tone("ok", "Active")
        elif self._error_text:
            self.btn_retry.setVisible(True)
            self.pill_provider.set_tone("err", "Unavailable")
            self.pill_bodies.set_tone("neutral", "Bodies: 0")
            self.pill_depth.set_tone("neutral", "Distance: --")
            self.pill_energy.set_tone("neutral", "Energy: 0%")
            self.canvas.clear_frame("Body Tracking Unavailable", self._error_text)
        else:
            self.btn_retry.setVisible(False)
            self.pill_provider.set_tone("neutral", "Idle")
            self.pill_bodies.set_tone("neutral", "Bodies: 0")
            self.pill_depth.set_tone("neutral", "Distance: --")
            self.pill_energy.set_tone("neutral", "Energy: 0%")
            self.canvas.clear_frame(
                "Body Tracking Idle",
                "Connect your PlayStation 4 Camera — body tracking activates automatically on this tab.",
            )

    def update_body_metrics(self, body_frame: Optional[dict]) -> None:
        if not body_frame:
            return
        prov = str(body_frame.get("provider") or "None")
        ms = float(body_frame.get("inference_ms") or 0.0)
        bodies = body_frame.get("bodies") or []
        self.pill_provider.set_tone("ok", f"{prov} · {ms:.1f} ms")
        if bodies:
            b0 = bodies[0]
            self.pill_bodies.set_tone("ok", f"Bodies: {len(bodies)}")
            self.pill_depth.set_tone("neutral", f"Distance: {float(b0.get('depth_m', 0.0)):.2f} m")
            energy_pct = int(round(max(0.0, min(1.0, float(b0.get("energy_norm", 0.0)))) * 100.0))
            self.pill_energy.set_tone("ok" if energy_pct > 15 else "neutral", f"Energy: {energy_pct}%")
        else:
            self.pill_bodies.set_tone("neutral", "Bodies: 0")
            self.pill_depth.set_tone("neutral", "Distance: --")
            self.pill_energy.set_tone("neutral", "Energy: 0%")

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
        self.lbl_skel_tag.setStyleSheet(tag_css)
        self.lbl_sil_tag.setStyleSheet(tag_css)
        self.lbl_mirror_tag.setStyleSheet(tag_css)
        for w in self._theme_widgets:
            w.refresh_theme()


__all__ = ["BODY_SKELETON_BONES", "BodyPage", "render_body_overlay"]
