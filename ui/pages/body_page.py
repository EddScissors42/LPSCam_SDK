"""
Dedicated On-Demand ONNX Runtime Body Tracking Page for LPSCam Preview (Qt 6).
Automatically activates `LPSCam_EnableBodyTracking(True)` when entered and disables it
immediately when leaving the tab so AI/GPU/CPU AI usage is 0% outside this page.

Renders a clean privacy-friendly view in the look of Kinect Studio's depth image: ONLY the player's silhouette
and the 25 Kinect v2 joints a game gets from LPSCam_ReadKinectBodies, plus the measured room as dots in the 3D view
(no raw RGB camera image behind it).
"""
from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.body_inspector import BodyInspector
from ui.kinect_look import BONE_INFERRED_BGR, BONE_TRACKED_BGR, JOINT_TRACKED_BGR, KINECT_BONES
from ui.orbit_view import SkeletonScene
from ui.room_cloud import RoomPoints
from ui.theme import PALETTE
from ui.widgets import (
    CameraPreviewCanvas,
    CardSectionHeader,
    IDLE_TEXTS,
    SegmentedControl,
    SettingRow,
    StatusPill,
    ToggleSwitch,
)

# TrackingState limits of PSCamera10.dll (LPSCAM_KINECT_*_MIN_CONF in lpscam.h)
TRACKED_MIN_CONF = 0.30
INFERRED_MIN_CONF = 0.10

PLAYER_GREY_BGR = (182, 182, 182)
PLAYER_EDGE_BGR = (24, 24, 24)

# Per-slot colors in BGR (1P-4P): the radar dots, and the silhouette edge when two or more players are in view.
# Keyed by the 1-based slot number, which is also the silhouette mask value (slot + 1).
# body_id is NOT a slot: LPSCamService makes it monotonic (+1 per acquisition), so it can exceed 4.
_SLOT_COLORS_BGR: dict[int, tuple[tuple[int, int, int], tuple[int, int, int]]] = {
    # slot_id (1-based): (fill_bgr, contour_bgr)
    1: ((185, 96, 18), (255, 206, 86)),
    2: ((46, 120, 230), (96, 188, 255)),
    3: ((95, 185, 58), (150, 245, 115)),
    4: ((190, 78, 205), (245, 150, 255)),
}


SUBTITLE = "The skeleton a game gets."


def _slot_number(body: dict) -> int:
    """1-based slot of a body dict (matches the mask value and the _SLOT_COLORS_BGR key)."""
    try:
        return int(body.get("slot", 0)) + 1
    except (TypeError, ValueError):
        return 1

_STUDIO_BG_CACHE: dict[tuple[int, int], np.ndarray] = {}


def _get_studio_backdrop(width: int, height: int) -> np.ndarray:
    """Builds and caches a dark grey empty room in the style of a depth image (no RGB video)."""
    key = (int(width), int(height))
    cached = _STUDIO_BG_CACHE.get(key)
    if cached is not None:
        return cached.copy()

    w, h = key
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    # Back wall, darker towards the corners; the floor gets lighter as it comes closer to the camera
    grey = 58.0 - 26.0 * np.clip(xs * xs * 0.8 + (ys - 0.45) ** 2 * 1.6, 0.0, 1.0)
    grey = grey + np.clip((ys - 0.78) / 0.22, 0.0, 1.0) * 16.0 - (ys > 0.78) * 6.0
    bg = cv2.cvtColor(np.clip(grey, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    if len(_STUDIO_BG_CACHE) >= 6:
        _STUDIO_BG_CACHE.clear()
    _STUDIO_BG_CACHE[key] = bg
    return bg.copy()


def kinect_image_joints(lm: np.ndarray) -> np.ndarray:
    """
    The 25 Kinect v2 joints of one body as (u, v, confidence), from its 33 landmarks (x, y, z, visibility, ...).
    Image half of convert_slot_to_kinect (native/tracking/kinect_body_mapping.hpp): keep both in step.
    """
    p = np.column_stack((lm[:33, 0], lm[:33, 1], np.clip(np.nan_to_num(lm[:33, 3]), 0.0, 1.0))).astype(np.float64)

    def lerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        return np.array((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, min(a[2], b[2])))

    def palm(index: int, pinky: int, thumb: int) -> np.ndarray:
        parts = [(p[i], k * p[i, 2]) for i, k, lo in ((index, 0.42, 0.25), (pinky, 0.36, 0.25), (thumb, 0.22, 0.28))
                 if p[i, 2] >= lo]
        if not parts:
            return p[pinky] if p[pinky, 2] > p[index, 2] else p[index]
        total = sum(k for _, k in parts)
        return np.array((*(sum(q[:2] * k for q, k in parts) / total), max(q[2] for q, _ in parts)))

    def hand_tip(wrist: np.ndarray, hand: np.ndarray) -> np.ndarray:
        return np.array((*(hand[:2] + (hand[:2] - wrist[:2]) * 0.6), hand[2]))

    def thumb_tip(wrist: np.ndarray, hand: np.ndarray, thumb: int) -> np.ndarray:
        if p[thumb, 2] >= 0.25:
            return np.array((p[thumb, 0], p[thumb, 1], min(hand[2], max(0.42, p[thumb, 2]))))
        return np.array((*(wrist[:2] + (hand[:2] - wrist[:2]) * 0.65), hand[2]))

    hip_c, sh_c = lerp(p[23], p[24], 0.5), lerp(p[11], p[12], 0.5)
    def reach(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
        return np.array((*(a[:2] + (b[:2] - a[:2]) * t), b[2]))

    # Kinect v2 proportions (kHeadReachUv, kSpineMid, kNeck, kHipWidthUv)
    head = reach(sh_c, lerp(lerp(p[7], p[8], 0.5), p[0], 0.5), 1.12)
    hand_l, hand_r = palm(19, 17, 21), palm(20, 18, 22)
    return np.array((
        hip_c, lerp(hip_c, sh_c, 0.573), lerp(sh_c, head, 0.315), head,
        p[11], p[13], p[15], hand_l,
        p[12], p[14], p[16], hand_r,
        reach(hip_c, p[23], 0.79), p[25], p[27], p[31],
        reach(hip_c, p[24], 0.79), p[26], p[28], p[32],
        sh_c, hand_tip(p[15], hand_l), thumb_tip(p[15], hand_l, 21), hand_tip(p[16], hand_r), thumb_tip(p[16], hand_r, 22),
    ))


def _draw_kinect_skeleton(vis: np.ndarray, joints: np.ndarray) -> None:
    """Thin bones and small square joints: green / white = Tracked, orange = Inferred, nothing = NotTracked."""
    h, w = vis.shape[:2]
    conf = joints[:, 2]
    shown = (conf >= INFERRED_MIN_CONF) & np.isfinite(joints).all(axis=1) & (np.abs(joints[:, :2]) < 4.0).all(axis=1)
    pts = [(int(u * w), int(v * h)) if ok else (0, 0) for (u, v, _), ok in zip(joints, shown, strict=True)]
    scale = min(w, h) / 330.0
    thick, half = max(1, round(scale)), max(2, round(scale * 1.6))
    for a, b in KINECT_BONES:
        if shown[a] and shown[b]:
            tracked = min(conf[a], conf[b]) >= TRACKED_MIN_CONF
            cv2.line(vis, pts[a], pts[b], BONE_TRACKED_BGR if tracked else BONE_INFERRED_BGR, thick, cv2.LINE_AA)
    for (x, y), c, ok in zip(pts, conf, shown, strict=True):
        if ok:
            color = JOINT_TRACKED_BGR if c >= TRACKED_MIN_CONF else BONE_INFERRED_BGR
            cv2.rectangle(vis, (x - half, y - half), (x + half, y + half), color, -1)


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
    cv2.putText(vis, f"RADAR - {depth_src}", (x0 + 8, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, hdr_col, 1, cv2.LINE_AA)

    # Plot tracked bodies in metric (X, Z) space
    for b in bodies:
        depth_m = float(b.get("depth_m", 2.0))
        z_m = max(0.3, min(max_z, depth_m))
        x_m = float(b.get("center_x_m", 0.0))
        if mirror:
            x_m = -x_m
        px = int(round(cx + (x_m / max_z) * max_r))
        py = int(round(cy - (z_m / max_z) * max_r))
        px = max(x0 + 6, min(x1 - 6, px))
        py = max(y0 + 18, min(cy - 4, py))

        slot_id = _slot_number(b)
        fill_bgr, contour_bgr = _SLOT_COLORS_BGR.get(slot_id, _SLOT_COLORS_BGR[1])
        cv2.circle(vis, (px, py), 7, fill_bgr, -1, cv2.LINE_AA)
        cv2.circle(vis, (px, py), 4, contour_bgr, -1, cv2.LINE_AA)
        cv2.circle(vis, (px, py), 2, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(
            vis,
            f"{depth_m:.2f}m",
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
    Renders a pure silhouette + Kinect v2 skeleton frame in the Kinect Studio look (NO RGB camera image).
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
            several = len(unique_ids) >= 2
            edge_bgr = _SLOT_COLORS_BGR.get(slot_id, _SLOT_COLORS_BGR[1])[1] if several else PLAYER_EDGE_BGR
            bin_small = (mask == slot_id).astype(np.uint8) * 255
            smooth = cv2.resize(bin_small, (w, h), interpolation=cv2.INTER_LINEAR)
            smooth = cv2.GaussianBlur(smooth, (5, 5), 0)
            fg = smooth >= 120
            if not np.any(fg):
                continue

            # Flat light grey cutout, like the player in a depth image
            alpha = np.where(fg, smooth, 0).astype(np.float32) * (0.94 / 255.0)
            fill_layer = np.empty_like(vis)
            fill_layer[:, :] = PLAYER_GREY_BGR
            vis = cv2.blendLinear(vis, fill_layer, 1.0 - alpha, alpha)

            # Dark edge alone, slot color with two or more players
            contours, _ = cv2.findContours(fg.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(vis, contours, -1, edge_bgr, 2, cv2.LINE_AA)

    # 2. The skeleton a game reads
    bodies = (body_frame or {}).get("bodies") or ()
    if show_skeleton:
        for body in bodies:
            lm = body.get("landmarks")
            if lm is not None and lm.shape[0] >= 33:
                _draw_kinect_skeleton(vis, kinect_image_joints(lm))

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


class OrbitCanvas(CameraPreviewCanvas):
    """Canvas that reports mouse drags, wheel steps and double clicks while the 3D view is shown."""

    orbited = Signal(float, float)
    zoomed = Signal(float)
    view_reset = Signal()

    def __init__(self, font_heading: str = "", font_body: str = "", parent=None):
        super().__init__(font_heading, font_body, parent)
        self._interactive = False
        self._drag_from: Optional[QPointF] = None

    def set_interactive(self, on: bool) -> None:
        self._interactive = bool(on)
        self._drag_from = None
        if on:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def mousePressEvent(self, event) -> None:
        if self._interactive and event.button() == Qt.MouseButton.LeftButton:
            self._drag_from = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._drag_from is not None:
            delta = event.position() - self._drag_from
            self._drag_from = event.position()
            self.orbited.emit(float(delta.x()), float(delta.y()))

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_from is not None:
            self._drag_from = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)

    def mouseDoubleClickEvent(self, event) -> None:
        if self._interactive:
            self.view_reset.emit()

    def wheelEvent(self, event) -> None:
        if self._interactive:
            self.zoomed.emit(event.angleDelta().y() / 120.0)
            event.accept()
        else:
            super().wheelEvent(event)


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
        self._idle_text: Optional[tuple[str, str]] = None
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
            SUBTITLE,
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

        self.seg_view = SegmentedControl(
            ["2D", "3D"],
            tooltips=["Silhouette and skeleton from the front",
                      "Drag to turn, wheel to zoom, double click to reset. Shows depth errors the front view hides.\n"
                      "Room Points draws the room around the skeleton."],
            font_heading=self.font_heading,
            parent=self,
        )
        self.seg_view.indexChanged.connect(self._on_view_changed)
        hdr.addWidget(self.seg_view, alignment=Qt.AlignmentFlag.AlignVCenter)
        self.lbl_inspector_tag = QLabel("Inspector", self)
        self.chk_inspector = ToggleSwitch("", self)
        self.chk_inspector.setToolTip("Live charts and the 25 joints of one player")
        self.chk_inspector.toggled.connect(self._on_inspector_toggled)
        hdr.addWidget(self.lbl_inspector_tag, alignment=Qt.AlignmentFlag.AlignVCenter)
        hdr.addWidget(self.chk_inspector, alignment=Qt.AlignmentFlag.AlignVCenter)

        self.pill_provider = StatusPill("Idle", "neutral", self.font_heading, self)
        self._theme_widgets.append(self.pill_provider)
        hdr.addWidget(self.pill_provider, alignment=Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(hdr)

        # Live Silhouette & Skeleton Studio Canvas (No RGB video)
        self.canvas = OrbitCanvas(self.font_heading, self.font_body, self)
        self.canvas.clear_frame(
            "Body Tracking Ready",
            "Connect your PlayStation 4 Camera — silhouette & skeleton tracking starts automatically.",
        )
        self._theme_widgets.append(self.canvas)
        layout.addWidget(self.canvas, stretch=1)

        # 3D buttons over the canvas, top right (the badge is top left)
        self.view_bar = QFrame(self.canvas)
        self.view_bar.setObjectName("viewBar")
        bar = QHBoxLayout(self.view_bar)
        bar.setContentsMargins(6, 4, 6, 4)
        bar.setSpacing(4)
        self.btn_views: dict[str, QPushButton] = {}
        for key, text in (("front", "Front"), ("side", "Side"), ("top", "Top"), ("axes", "Axes")):
            btn = QPushButton(text, self.view_bar)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            bar.addWidget(btn)
            self.btn_views[key] = btn
        self.btn_views["axes"].setCheckable(True)
        self.btn_views["axes"].setToolTip("Bone orientation at shoulders, wrists and hands: X red, Y green (along the bone), Z blue")
        self.view_bar.setVisible(False)
        self.canvas.installEventFilter(self)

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
            "No camera image",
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

        self.lbl_room_tag = QLabel("Room Points", row_overlays)
        self.chk_room = ToggleSwitch("", row_overlays)
        self.chk_room.setToolTip("What both lenses measure around you, as dots. Plain walls stay empty: they give nothing to compare.")
        row_overlays.control_layout.addWidget(self.lbl_room_tag)
        row_overlays.control_layout.addWidget(self.chk_room)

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
            self.chk_room.toggled.connect(lambda _v: self._on_display_option_changed())
            self.chk_mirror.toggled.connect(lambda _v: self._on_display_option_changed())

        self._theme_widgets.extend(
            [self.seg_view, self.chk_inspector, row_overlays, self.chk_skeleton, self.chk_silhouette, self.chk_depth_radar, self.chk_room,
             self.chk_mirror]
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

        self.inspector = BodyInspector(self.font_heading, self.font_body, self)
        self.inspector.setVisible(False)
        layout.addWidget(self.inspector)

        self.scene = SkeletonScene()
        self._show_layers_of_view()
        for key in ("front", "side", "top"):
            self.btn_views[key].clicked.connect(lambda _c=False, k=key: self._change_view(lambda: self.scene.set_preset(k)))
        self.btn_views["axes"].toggled.connect(lambda _on: self._notify_display())
        self.canvas.orbited.connect(lambda dx, dy: self._change_view(lambda: self.scene.view.orbit(dx, dy)))
        self.canvas.zoomed.connect(lambda steps: self._change_view(lambda: self.scene.view.zoom(steps)))
        self.canvas.view_reset.connect(lambda: self._change_view(self.scene.reset))

    # ------------------------------------------------------ 3D view & inspector
    def is_3d(self) -> bool:
        return self.seg_view.currentIndex() == 1

    def inspector_enabled(self) -> bool:
        return self.chk_inspector.isChecked()

    def needs_kinect_frames(self) -> bool:
        return self.is_3d() or self.inspector_enabled()

    def show_room_points(self) -> bool:
        return self.is_3d() and self.chk_room.isChecked()

    def render_3d(self, kinect_frame: Optional[dict], cloud: Optional[RoomPoints] = None) -> np.ndarray:
        aspect = self.canvas.width() / max(1, self.canvas.height())  # fill the canvas: no side bars
        return self.scene.render(
            (kinect_frame or {}).get("bodies") or (),
            width=int(min(1500, max(600, 600 * aspect))),
            axes=self.btn_views["axes"].isChecked(),
            mirror=self.is_mirror_enabled(),
            cloud=cloud,
        )

    def _notify_display(self) -> None:
        if self._on_display_option_changed is not None:
            self._on_display_option_changed()

    def _change_view(self, change: Callable[[], None]) -> None:
        change()
        self._notify_display()

    def _on_view_changed(self, _index: int) -> None:
        self.canvas.set_interactive(self.is_3d())
        self._show_layers_of_view()
        self.view_bar.setVisible(self.is_3d())
        self._place_view_bar()
        self._notify_display()

    def _show_layers_of_view(self) -> None:
        for w in (self.lbl_skel_tag, self.chk_skeleton, self.lbl_sil_tag, self.chk_silhouette, self.lbl_radar_tag, self.chk_depth_radar):
            w.setVisible(not self.is_3d())
        for w in (self.lbl_room_tag, self.chk_room):
            w.setVisible(self.is_3d())

    def _on_inspector_toggled(self, on: bool) -> None:
        self.controls_card.setVisible(not on)
        self.inspector.setVisible(on)
        self.inspector.reset()
        self._notify_display()

    def _place_view_bar(self) -> None:
        self.view_bar.adjustSize()
        self.view_bar.move(self.canvas.width() - self.view_bar.width() - 10, 9)

    def eventFilter(self, watched, event) -> bool:
        if watched is self.canvas and event.type() == QEvent.Type.Resize:
            self._place_view_bar()
        return super().eventFilter(watched, event)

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
        self._show_watching(0)
        self.inspector.reset()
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
            if self._idle_text:
                self.canvas.clear_frame(*self._idle_text)
            else:
                self.canvas.clear_frame(
                    "Body Tracking Idle",
                    "Connect your PlayStation 4 Camera — silhouette & skeleton tracking activates automatically.",
                )

    def set_hardware_state(self, state: str) -> None:
        text = IDLE_TEXTS.get(state)
        if text != self._idle_text:
            self._idle_text = text
            if not (self._starting or self._active or self._error_text):
                self.set_active_state(False)

    _last_ms = 0.0
    _watching = 0

    def _show_watching(self, n: int) -> None:
        """People in view without a skeleton: the service sends a game only who dances."""
        if n != self._watching:
            self._watching = n
            self.lbl_sub.setText(f"{n} {'person' if n == 1 else 'people'} watching: dance to join." if n else SUBTITLE)

    def update_body_metrics(self, body_frame: Optional[dict]) -> None:
        if not body_frame:
            return
        self._show_watching(int(body_frame.get("watching") or 0))
        prov = str(body_frame.get("provider") or "None")
        ms = self._last_ms = float(body_frame.get("inference_ms") or 0.0) or self._last_ms  # 0: no AI run in this frame
        skalitz_tag = "Skalitz · " if body_frame.get("skalitz_active") else ""
        bodies = body_frame.get("bodies") or []
        self.pill_provider.set_tone("ok", f"{skalitz_tag}{prov} · {ms:.1f} ms")
        if bodies:
            # One reading per tracked slot (P1..P4, slot order). A single body keeps the 1P text.
            ordered = sorted(bodies, key=_slot_number)
            self.pill_bodies.set_tone("ok", f"Bodies: {len(bodies)}")
            n_stereo = sum(1 for b in ordered if str(b.get("depth_source") or "") == "Stereo")
            energy = [
                int(round(max(0.0, min(1.0, float(b.get("energy_norm", 0.0)))) * 100.0)) for b in ordered
            ]
            if len(ordered) == 1:
                depth_txt = f"{float(ordered[0].get('depth_m', 0.0)):.2f} m · {'Stereo' if n_stereo else 'Mono'}"
                energy_txt = f"{energy[0]}%"
            elif len(ordered) == 2:
                depth_txt = " · ".join(f"P{_slot_number(b)} {float(b.get('depth_m', 0.0)):.2f}" for b in ordered) + " m"
                energy_txt = " · ".join(f"P{_slot_number(b)} {e}%" for b, e in zip(ordered, energy, strict=True))
            else:  # no room for names: the n-th number is player n, "–" = nobody in that place
                by_place = {_slot_number(b): (f"{float(b.get('depth_m', 0.0)):.1f}", str(e)) for b, e in zip(ordered, energy, strict=True)}
                places = [by_place.get(n, ("–", "–")) for n in range(1, max(by_place) + 1)]
                depth_txt = " · ".join(d for d, _e in places) + " m"
                energy_txt = " · ".join(e for _d, e in places) + "%"
            self.pill_depth.set_tone("ok" if n_stereo > 0 else "neutral", f"Distance: {depth_txt}")
            self.pill_energy.set_tone("ok" if max(energy) >= 26 else "neutral", f"Energy: {energy_txt}")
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
        self.lbl_room_tag.setStyleSheet(tag_css)
        self.lbl_mirror_tag.setStyleSheet(tag_css)
        self.lbl_inspector_tag.setStyleSheet(tag_css)
        self.view_bar.setStyleSheet(
            "QFrame#viewBar { background-color: rgba(13, 16, 23, 195); border: 1px solid rgba(255, 255, 255, 45); border-radius: 12px; }"
            f"QPushButton {{ color: #F2F4F8; background: transparent; border: 1px solid transparent; border-radius: 7px; padding: 1px 7px; "
            f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; }}"
            "QPushButton:hover { background-color: rgba(255, 255, 255, 40); }"
            "QPushButton:focus { border-color: #F2F4F8; }"
            f"QPushButton:checked {{ background-color: {PALETTE['ps_blue']}; }}")
        for w in self._theme_widgets:
            w.refresh_theme()


__all__ = ["KINECT_BONES", "BodyPage", "kinect_image_joints", "render_body_canvas", "render_body_overlay"]
