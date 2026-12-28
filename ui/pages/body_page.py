"""
Dedicated On-Demand ONNX Runtime Body Tracking Page for LPSCam Camera Viewer (Qt 6).
Automatically activates `LPSCam_EnableBodyTracking(True)` when entered and disables it
immediately when leaving the tab so AI/GPU/CPU AI usage is 0% outside this page.

Renders a clean privacy-friendly studio view with ONLY the player's silhouette and
33-landmark skeleton (no raw RGB camera image behind it).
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

# Per-slot PlayStation silhouette & skeleton colors in BGR (1P-4P).
# Keyed by the 1-based slot number, which is also the silhouette mask value (slot + 1).
# body_id is NOT a slot: LPSCamService makes it monotonic (+1 per acquisition), so it can exceed 4.
_SLOT_COLORS_BGR: dict[int, tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]] = {
    # slot_id (1-based): (silhouette_fill_bgr, contour_bgr, bone_bgr)
    1: ((185, 96, 18), (255, 206, 86), (255, 224, 102)),
    2: ((46, 120, 230), (96, 188, 255), (120, 210, 255)),
    3: ((95, 185, 58), (150, 245, 115), (175, 255, 145)),
    4: ((190, 78, 205), (245, 150, 255), (255, 180, 255)),
}


def _slot_number(body: dict) -> int:
    """1-based slot of a body dict (matches the mask value and the _SLOT_COLORS_BGR key)."""
    try:
        return int(body.get("slot", 0)) + 1
    except (TypeError, ValueError):
        return 1

_STUDIO_BG_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_studio_backdrop(width: int, height: int) -> np.ndarray:
    """Builds and caches a sleek dark PlayStation sensor backdrop (no RGB video)."""
    key = (int(width), int(height))
    cached = _STUDIO_BG_CACHE.get(key)
    if cached is not None:
        return cached.copy()

    w, h = key
    # Smooth midnight navy vertical gradient
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    bg = np.empty((h, w, 3), dtype=np.uint8)
    bg[:, :, 0] = np.clip(24.0 + ys * 22.0, 0, 255).astype(np.uint8)  # B
    bg[:, :, 1] = np.clip(16.0 + ys * 12.0, 0, 255).astype(np.uint8)  # G
    bg[:, :, 2] = np.clip(11.0 + ys * 8.0, 0, 255).astype(np.uint8)   # R

    # Subtle radial spotlight behind center player zone
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    yn = (ys - 0.50) * 1.45
    glow = np.exp(-(xs * xs * 1.8 + yn * yn * 1.8))
    bg[:, :, 0] = np.clip(bg[:, :, 0].astype(np.float32) + glow * 26.0, 0, 255).astype(np.uint8)
    bg[:, :, 1] = np.clip(bg[:, :, 1].astype(np.float32) + glow * 13.0, 0, 255).astype(np.uint8)
    bg[:, :, 2] = np.clip(bg[:, :, 2].astype(np.float32) + glow * 4.0, 0, 255).astype(np.uint8)

    # Subtle studio floor grid lines for depth perception
    horizon_y = int(h * 0.78)
    cv2.line(bg, (0, horizon_y), (w, horizon_y), (58, 40, 28), 1, cv2.LINE_AA)
    for frac in (0.83, 0.89, 0.96):
        gy = int(h * frac)
        cv2.line(bg, (0, gy), (w, gy), (48, 33, 23), 1, cv2.LINE_AA)
    cx = w // 2
    for offset in (-3, -2, -1, 0, 1, 2, 3):
        top_x = cx + offset * (w // 12)
        bot_x = cx + offset * (w // 4)
        cv2.line(bg, (top_x, horizon_y), (bot_x, h), (46, 31, 22), 1, cv2.LINE_AA)

    if len(_STUDIO_BG_CACHE) >= 6:
        _STUDIO_BG_CACHE.clear()
    _STUDIO_BG_CACHE[key] = bg
    return bg.copy()


def _draw_depth_radar(
    vis: np.ndarray,
    bodies: tuple | list,
    *,
    mirror: bool = True,
) -> None:
    """
    Draws a sleek top-down Play-Space Depth Radar inset in the bottom-right corner
    showing real metric (X, Z) body positions inside the PS4 Camera 76-deg FOV cone.
    """
    h, w = vis.shape[:2]
    rw, rh = 136, 114
    if w < rw + 28 or h < rh + 28:
        return
    x0 = w - rw - 12
    y0 = h - rh - 12
    x1 = x0 + rw
    y1 = y0 + rh

    # Translucent dark glass backing
    roi = vis[y0:y1, x0:x1]
    overlay = roi.copy()
    cv2.rectangle(overlay, (0, 0), (rw - 1, rh - 1), (22, 16, 12), -1)
    cv2.addWeighted(overlay, 0.78, roi, 0.22, 0, roi)
    cv2.rectangle(vis, (x0, y0), (x1 - 1, y1 - 1), (86, 62, 44), 1, cv2.LINE_AA)

    # Camera origin at bottom-center of radar, range 0..4.0 m upward
    cx = x0 + rw // 2
    cy = y1 - 14
    max_z = 4.0
    max_r = float(rh - 28)

    # 76-degree PS4 Camera HFOV cone lines
    half_rad = np.deg2rad(38.0)
    for sign in (-1.0, 1.0):
        ex = int(round(cx + sign * np.sin(half_rad) * max_r))
        ey = int(round(cy - np.cos(half_rad) * max_r))
        cv2.line(vis, (cx, cy), (ex, ey), (78, 56, 38), 1, cv2.LINE_AA)

    # Range arcs (1m, 2m, 3m, 4m)
    for m in (1.0, 2.0, 3.0, 4.0):
        rad = int(round((m / max_z) * max_r))
        if rad > 4:
            cv2.ellipse(vis, (cx, cy), (rad, rad), 0, -128, -52, (66, 48, 34), 1, cv2.LINE_AA)

    # Camera sensor marker at apex
    cv2.circle(vis, (cx, cy), 3, (255, 206, 86), -1, cv2.LINE_AA)

    # Header tag
    depth_src = "STEREO" if any(b.get("depth_source") == "Stereo" for b in bodies) else "DEPTH"
    hdr_col = (140, 235, 130) if depth_src == "STEREO" else (180, 162, 142)
    cv2.putText(vis, f"RADAR · {depth_src}", (x0 + 8, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, hdr_col, 1, cv2.LINE_AA)

    # Plot tracked bodies in metric (X, Z) space
    for b in bodies:
        z_m = max(0.3, min(max_z, float(b.get("depth_m", 2.0))))
        x_m = float(b.get("center_x_m", 0.0))
        if mirror:
            x_m = -x_m
        px = int(round(cx + (x_m / 2.2) * (rw * 0.44)))
        py = int(round(cy - (z_m / max_z) * max_r))
        px = max(x0 + 6, min(x1 - 6, px))
        py = max(y0 + 18, min(cy - 4, py))

        slot_id = _slot_number(b)
        fill_bgr, contour_bgr, _ = _SLOT_COLORS_BGR.get(slot_id, _SLOT_COLORS_BGR[1])
        cv2.circle(vis, (px, py), 7, fill_bgr, -1, cv2.LINE_AA)
        cv2.circle(vis, (px, py), 4, contour_bgr, -1, cv2.LINE_AA)
        cv2.circle(vis, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"{z_m:.2f}m",
            (max(x0 + 6, min(x1 - 36, px - 14)), max(y0 + 26, py - 9)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.34,
            (240, 236, 230),
            1,
            cv2.LINE_AA,
        )


def render_body_canvas(
    body_frame: Optional[dict],
    mask: Optional[np.ndarray] = None,
    *,
    width: int = 640,
    height: int = 400,
    show_skeleton: bool = True,
    show_silhouette: bool = True,
    show_depth_radar: bool = True,
    mirror: bool = True,
) -> np.ndarray:
    """
    Renders a pure silhouette + 33-landmark skeleton studio frame (NO RGB camera image).
    Draws in raw unmirrored coordinates first and applies horizontal mirror at the end
    so mask and skeleton stay 100% pixel-aligned.
    """
    w = max(64, int(width))
    h = max(64, int(height))
    vis = _get_studio_backdrop(w, h)

    # 1. Anti-aliased player silhouette(s)
    if show_silhouette and mask is not None and mask.size > 0 and np.any(mask > 0):
        unique_ids = [int(v) for v in np.unique(mask) if v > 0]
        for slot_id in unique_ids:
            fill_bgr, contour_bgr, _ = _SLOT_COLORS_BGR.get(slot_id, _SLOT_COLORS_BGR[1])
            bin_small = (mask == slot_id).astype(np.uint8) * 255
            smooth = cv2.resize(bin_small, (w, h), interpolation=cv2.INTER_LINEAR)
            smooth = cv2.GaussianBlur(smooth, (5, 5), 0)
            fg = smooth >= 120
            if not np.any(fg):
                continue

            # Luminous body fill blended over dark studio backdrop
            alpha = (smooth.astype(np.float32) / 255.0) * 0.72
            alpha = np.where(fg, alpha, 0.0)[:, :, None]
            fill_layer = np.empty_like(vis)
            fill_layer[:, :] = fill_bgr
            vis = np.clip(
                vis.astype(np.float32) * (1.0 - alpha) + fill_layer.astype(np.float32) * alpha,
                0,
                255,
            ).astype(np.uint8)

            # Crisp neon silhouette outline
            contours, _ = cv2.findContours(fg.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(vis, contours, -1, contour_bgr, 2, cv2.LINE_AA)

    # 2. High-contrast 33-landmark skeleton
    bodies = (body_frame or {}).get("bodies") or ()
    if show_skeleton and bodies:
        for body in bodies:
            lm = body.get("landmarks")
            if lm is None or lm.shape[0] < 33:
                continue
            slot_id = _slot_number(body)
            fill_bgr, contour_bgr, bone_bgr = _SLOT_COLORS_BGR.get(slot_id, _SLOT_COLORS_BGR[1])

            # Soft outer glow + crisp inner skeleton bones
            for a, b in BODY_SKELETON_BONES:
                if lm[a, 3] > 0.35 and lm[b, 3] > 0.35:
                    p1 = (int(lm[a, 0] * w), int(lm[a, 1] * h))
                    p2 = (int(lm[b, 0] * w), int(lm[b, 1] * h))
                    cv2.line(vis, p1, p2, fill_bgr, 6, cv2.LINE_AA)
                    cv2.line(vis, p1, p2, bone_bgr, 2, cv2.LINE_AA)

            # Clean head ring anchored on nose (0), scaled by shoulder width
            if lm[0, 3] > 0.35:
                hx, hy = int(lm[0, 0] * w), int(lm[0, 1] * h)
                head_r = 16
                if lm[11, 3] > 0.35 and lm[12, 3] > 0.35:
                    sh_dist = float(np.hypot((lm[11, 0] - lm[12, 0]) * w, (lm[11, 1] - lm[12, 1]) * h))
                    head_r = int(max(10, min(28, sh_dist * 0.26)))
                cv2.circle(vis, (hx, hy), head_r, fill_bgr, 4, cv2.LINE_AA)
                cv2.circle(vis, (hx, hy), head_r, contour_bgr, 2, cv2.LINE_AA)

            # Layered joint circles (skip tiny face sub-points 1..10 for a clean Kinect-style look)
            for idx in range(33):
                if 1 <= idx <= 10:
                    continue
                if lm[idx, 3] > 0.35:
                    px, py = int(lm[idx, 0] * w), int(lm[idx, 1] * h)
                    cv2.circle(vis, (px, py), 6, (18, 26, 44), -1, cv2.LINE_AA)
                    cv2.circle(vis, (px, py), 4, contour_bgr, -1, cv2.LINE_AA)
                    cv2.circle(vis, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)

    if mirror:
        vis = cv2.flip(vis, 1)

    # Subtle prompt when tracking is active but nobody is in frame yet
    if not bodies and (mask is None or not np.any(mask > 0)):
        msg = "Step in front of your PlayStation 4 Camera"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.48, min(0.70, w / 1100.0))
        (tw, th), _ = cv2.getTextSize(msg, font, scale, 1)
        tx = max(16, (w - tw) // 2)
        ty = int(h * 0.50) + th // 2
        cv2.putText(vis, msg, (tx, ty), font, scale, (168, 148, 128), 1, cv2.LINE_AA)

    # Top-down Play-Space Depth Radar inset (drawn after mirror so text stays readable)
    if show_depth_radar:
        _draw_depth_radar(vis, bodies, mirror=mirror)

    return vis


def render_body_overlay(
    frame_bgr: Optional[np.ndarray],
    body_frame: Optional[dict],
    mask: Optional[np.ndarray] = None,
    *,
    show_skeleton: bool = True,
    show_silhouette: bool = True,
    mirror: bool = True,
) -> np.ndarray:
    """
    Backward-compatible helper that renders ONLY silhouette + skeleton onto a clean
    dark studio canvas matching `frame_bgr`'s dimensions (or 640x400 if None).
    Never copies raw RGB camera pixels.
    """
    if frame_bgr is not None and frame_bgr.ndim >= 2:
        h, w = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    else:
        w, h = 640, 400
    return render_body_canvas(
        body_frame,
        mask,
        width=w,
        height=h,
        show_skeleton=show_skeleton,
        show_silhouette=show_silhouette,
        mirror=mirror,
    )


class BodyPage(QWidget):
    """Page 1: Dedicated On-Demand ONNX Runtime Body Tracking (Silhouette & Skeleton Only)."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        on_retry: Optional[Callable[[], None]] = None,
        on_display_option_changed: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent)
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body
        self._on_retry = on_retry
        self._on_display_option_changed = on_display_option_changed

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
            "Skalitz C++20 Engine — stereo depth, silhouette & 33-joint skeleton (runs only while this tab is open).",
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

        # Live Silhouette & Skeleton Studio Canvas (No RGB video)
        self.canvas = CameraPreviewCanvas(self.font_heading, self.font_body, self)
        self.canvas.clear_frame(
            "Body Tracking Ready",
            "Connect your PlayStation 4 Camera — silhouette & skeleton tracking starts automatically.",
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
            "Tracking Visualization & Readout",
            "Toggle skeleton or silhouette layers and inspect live ONNX Runtime metrics",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.controls_card,
        )
        self._theme_widgets.append(hdr_ctrl)
        ctrl_lay.addWidget(hdr_ctrl)

        row_overlays = SettingRow(
            "Display Layers",
            "Pure silhouette & skeleton rendering (no RGB camera image)",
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

        self.lbl_radar_tag = QLabel("Depth Radar", row_overlays)
        self.chk_depth_radar = ToggleSwitch("", row_overlays)
        self.chk_depth_radar.setChecked(True)
        row_overlays.control_layout.addSpacing(10)
        row_overlays.control_layout.addWidget(self.lbl_radar_tag)
        row_overlays.control_layout.addWidget(self.chk_depth_radar)

        self.lbl_mirror_tag = QLabel("Mirror", row_overlays)
        self.chk_mirror = ToggleSwitch("", row_overlays)
        self.chk_mirror.setChecked(True)
        row_overlays.control_layout.addSpacing(10)
        row_overlays.control_layout.addWidget(self.lbl_mirror_tag)
        row_overlays.control_layout.addWidget(self.chk_mirror)

        if self._on_display_option_changed is not None:
            self.chk_skeleton.toggled.connect(lambda _v: self._on_display_option_changed())
            self.chk_silhouette.toggled.connect(lambda _v: self._on_display_option_changed())
            self.chk_depth_radar.toggled.connect(lambda _v: self._on_display_option_changed())
            self.chk_mirror.toggled.connect(lambda _v: self._on_display_option_changed())

        self._theme_widgets.extend(
            [row_overlays, self.chk_skeleton, self.chk_silhouette, self.chk_depth_radar, self.chk_mirror]
        )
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

    def show_depth_radar_enabled(self) -> bool:
        return bool(self.chk_depth_radar.isChecked())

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
                "Connect your PlayStation 4 Camera — silhouette & skeleton tracking activates automatically.",
            )

    def update_body_metrics(self, body_frame: Optional[dict]) -> None:
        if not body_frame:
            return
        prov = str(body_frame.get("provider") or "None")
        ms = float(body_frame.get("inference_ms") or 0.0)
        skalitz_tag = "Skalitz · " if body_frame.get("skalitz_active") else ""
        bodies = body_frame.get("bodies") or []
        self.pill_provider.set_tone("ok", f"{skalitz_tag}{prov} · {ms:.1f} ms")
        if bodies:
            # One reading per tracked slot (P1..P4, slot order). A single body keeps the 1P text.
            ordered = sorted(bodies, key=_slot_number)
            self.pill_bodies.set_tone("ok", f"Bodies: {len(bodies)}")
            n_stereo = sum(1 for b in ordered if str(b.get("depth_source") or "") == "Stereo")
            d_tag = "Stereo" if n_stereo == len(ordered) else ("Mono" if n_stereo == 0 else "Stereo/Mono")
            energy = [
                int(round(max(0.0, min(1.0, float(b.get("energy_norm", 0.0)))) * 100.0)) for b in ordered
            ]
            if len(ordered) == 1:
                depth_txt = f"{float(ordered[0].get('depth_m', 0.0)):.2f} m"
                energy_txt = f"{energy[0]}%"
            else:
                depth_txt = " · ".join(
                    f"P{_slot_number(b)} {float(b.get('depth_m', 0.0)):.2f} m" for b in ordered
                )
                energy_txt = " · ".join(f"P{_slot_number(b)} {e}%" for b, e in zip(ordered, energy, strict=True))
            self.pill_depth.set_tone("ok" if n_stereo > 0 else "neutral", f"Distance: {depth_txt} · {d_tag}")
            self.pill_energy.set_tone("ok" if max(energy) >= 35 else "neutral", f"Energy: {energy_txt}")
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
        self.lbl_radar_tag.setStyleSheet(tag_css)
        self.lbl_mirror_tag.setStyleSheet(tag_css)
        for w in self._theme_widgets:
            w.refresh_theme()


__all__ = ["BODY_SKELETON_BONES", "BodyPage", "render_body_canvas", "render_body_overlay"]
