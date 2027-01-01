"""
Main PlayStation-Themed Qt 6 Window for LPSCam Preview (LPSCam SDK).
Features:
- Tab 0: Camera Preview (instant 60 FPS video or a depth map of both lenses, 0% AI/ONNX)
- Tab 1: Body Tracking (on-demand ONNX Runtime skeleton & silhouette via LPSCamService)
- Tab 2: Room Setup (top-down map and placement advice, same on-demand body tracking)
- Tab 3: Diagnostics (one-click check; releases the camera and only opens it for its own test)
- Without a camera none of them: a full-window page says so, with Diagnostics as its only button
- Full-window Settings page ("..." next to the version label slides the whole window to it, sidebar
  included; "<" or Esc slides back): General (read-only PlayStation 4 Camera driver status) and About.
  Driver install / repair / removal happen only in LPSCam SDK Setup (the installer).
- Crisp PlayStation Light Mode with subtitle "for PlayStation©Camera"
"""
from __future__ import annotations

import queue
import threading
import time
from typing import Callable, Optional

from PySide6.QtCore import QEvent, QSize, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from assets import ICON_APP_ICO_PATH, ICON_ARROW_DOWN_PATH, ICON_PSCAMERA_PATH
from lpscam_sdk import (
    PS4DriverInstaller,
    PS4UsbDevice,
    create_camera_backend,
)
from lpscam_sdk.diagnostics import frame_luma
from ui.icons import (
    generate_body_icons_pil,
    generate_diagnostics_icons_pil,
    generate_more_icon_pil,
    generate_pscam_icons_pil,
    generate_reload_icon_pil,
    generate_room_icons_pil,
    generate_settings_tab_icons_pil,
    generate_status_icons_pil,
    get_dropdown_arrow_url,
)
from ui.pages import BodyPage, DiagnosticsPage, NoCameraPage, PreviewPage, RoomPage, SettingsPage
from ui.pages.body_page import render_body_canvas
from ui.pages.preview_page import transform_preview_frame
from ui.room_cloud import RoomCloud, RoomPoints
from ui.stereo_view import StereoDepthWorker, colorize_depth, draw_depth_legend, lens_verdict
from ui.styles import build_main_stylesheet
from ui.theme import (
    FONT_BODY,
    FONT_HEADING,
    FONT_TITLE,
    PALETTE,
    apply_theme_palette,
    apply_windows_titlebar_theme,
    build_app_palette,
    load_custom_fonts_qt,
)
from ui.widgets import DeviceNavCard, SlidingStackedWidget, pil_to_qpixmap
from version import VERSION_STRING, WINDOW_TITLE

_PAGE_INDEX = {
    "preview": 0,
    "body": 1,
    "room": 2,
    "diagnostics": 3,
}
_BODY_PAGES = frozenset({"body", "room"})  # pages that run body tracking
_CAMERA_PAGES = _BODY_PAGES | {"preview"}  # pages that keep the shared camera stream running

_ROOT_SHELL, _ROOT_SETTINGS, _ROOT_NO_CAMERA = range(3)  # root_stack

_NO_DATA_AFTER_S = 2.0
_RESTART_AFTER_S = 6.0
# How long the camera has to be gone for the page that says so: one look can miss it, and a camera that was loading its
# firmware leaves the USB port for a moment before it comes back as a camera
_UNPLUGGED_S = 1.0
_BOOT_GAP_S = 5.0


class LPSCamSDKWindow(QMainWindow):
    """Primary window for LPSCam Preview (one page per component)."""

    status_ready_signal = Signal(dict, dict)
    # (generation, ok, error, backend): the backend object is handed to the UI thread, which owns self._backend
    preview_start_done_signal = Signal(int, bool, str, object)
    body_start_done_signal = Signal(int, bool, str, object)
    led_done_signal = Signal(bool, bool)  # asked for, accepted

    def __init__(
        self,
        parent=None,
        *,
        auto_poll: bool = True,
        initial_page: str = "preview",
        backend_factory: Callable[..., object] = create_camera_backend,
        diagnostics_probe: Optional[Callable[[], dict]] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(WINDOW_TITLE)
        self.resize(960, 620)
        self.setMinimumSize(880, 560)

        win_icon = ICON_APP_ICO_PATH if (ICON_APP_ICO_PATH and ICON_APP_ICO_PATH.exists()) else ICON_PSCAMERA_PATH
        if win_icon and win_icon.exists():
            self.setWindowIcon(QIcon(str(win_icon)))

        loaded_fonts = load_custom_fonts_qt()
        self.font_title = loaded_fonts.get("title", FONT_TITLE)
        self.font_heading = loaded_fonts.get("heading", FONT_HEADING)
        self.font_body = loaded_fonts.get("body", FONT_BODY)

        self._backend_factory = backend_factory
        self._diagnostics_probe = diagnostics_probe
        self._is_closing = False
        self._is_probing = False
        self._is_starting_preview = False
        self._is_starting_body = False
        self._body_tracking_active = False
        self._preview_generation = 0
        self._preview_failed_once = False
        self._body_failed_once = False
        self._camera_on = True  # the button in the sidebar; off = this window never opens the camera
        self._active_page = initial_page if initial_page in _PAGE_INDEX else "preview"
        # True while the full-window Settings page is shown (root_stack index 1): frame polling is paused
        self._settings_open = False
        self._no_camera = False  # no camera plugged in: NoCameraPage, or Diagnostics without the sidebar
        self._gone_at = 0.0  # when a camera that stopped answering counts as unplugged
        self._last_component = "preview"  # the page to show after Diagnostics without a camera
        self._hw_status: dict = {"state": "DISCONNECTED"}
        self._drv_info: dict = {}
        self._backend: Optional[object] = None
        self._preview_worker: Optional[threading.Thread] = None
        self._body_worker: Optional[threading.Thread] = None
        # FIFO queue for blocking LPSCam_EnableBodyTracking pipe calls (never run on the Qt UI thread)
        self._body_cmd_queue: "queue.Queue[Optional[Callable[[], None]]]" = queue.Queue()
        self._last_body_frame: Optional[dict] = None
        self._last_body_mask = None
        self._last_kinect_frame: Optional[dict] = None
        self._body_canvas_dirty = False
        self._last_data_t = time.monotonic()  # last picture or body frame that arrived
        self._no_data_shown = False
        self._last_probe_state = ""
        self._starting_backend: Optional[object] = None
        self._next_luma_t = 0.0
        self._depth_worker: Optional[StereoDepthWorker] = None
        self._depth_kind = ""  # what it computes: "map" (Camera Preview) or "room" (Body Tracking, 3D)
        self._room_points: Optional[RoomPoints] = None
        self._fps_frames = 0
        self._fps_t0 = time.monotonic()
        self._fps_display = 0.0
        self._body_fps_frames = 0
        self._body_fps_t0 = time.monotonic()
        self._body_fps_display = 0.0

        apply_theme_palette(False)
        self._load_pixmaps()
        self._setup_palette()
        self._setup_style()
        self._build_ui()
        try:
            apply_windows_titlebar_theme(int(self.winId()), False)
        except Exception:
            pass

        self.timer_preview = QTimer(self)
        self.timer_preview.timeout.connect(self._poll_preview_frame)

        self._connect_signals()
        if auto_poll:
            state = self._first_look()
            self._no_camera = state == "DISCONNECTED"
            self.diagnostics_page.set_camera_state(state, on_screen=False)
        self.switch_page(self._active_page, animate=False)

        if auto_poll:
            self._probe_status_async(use_cache=False)
            self.timer_probe = QTimer(self)
            self.timer_probe.timeout.connect(lambda: self._probe_status_async(use_cache=True))
            self.timer_probe.start(1200)
        else:
            self.timer_probe = None

    # =========================================================================
    # ASSETS & STYLING
    # =========================================================================
    def _load_pixmaps(self) -> None:
        p_cam_a, p_cam_i = generate_pscam_icons_pil(target_box=(38, 26), scale=4, dark_mode=False)
        p_body_a, p_body_i = generate_body_icons_pil(target_box=(38, 26), scale=4, dark_mode=False)
        p_room_a, p_room_i = generate_room_icons_pil(target_box=(38, 26), scale=4, dark_mode=False)
        p_diag_a, p_diag_i = generate_diagnostics_icons_pil(target_box=(38, 26), scale=4, dark_mode=False)
        p_err, p_ok, p_warn = generate_status_icons_pil(size=(38, 38), scale=4, dark_mode=False)
        p_rel_a, p_rel_d = generate_reload_icon_pil(size=(15, 15), scale=4, dark_mode=False)
        p_more_n, p_more_h = generate_more_icon_pil(size=(18, 18), scale=4, dark_mode=False)
        p_gear_a, p_gear_i, p_info_a, p_info_i = generate_settings_tab_icons_pil(size=(18, 18), scale=4, dark_mode=False)

        self.pix_cam_act = pil_to_qpixmap(p_cam_a, dpr=4.0)
        self.pix_cam_inact = pil_to_qpixmap(p_cam_i, dpr=4.0)
        self.pix_body_act = pil_to_qpixmap(p_body_a, dpr=4.0)
        self.pix_body_inact = pil_to_qpixmap(p_body_i, dpr=4.0)
        self.pix_room_act = pil_to_qpixmap(p_room_a, dpr=4.0)
        self.pix_room_inact = pil_to_qpixmap(p_room_i, dpr=4.0)
        self.pix_diag_act = pil_to_qpixmap(p_diag_a, dpr=4.0)
        self.pix_diag_inact = pil_to_qpixmap(p_diag_i, dpr=4.0)
        self.pix_diag_big = pil_to_qpixmap(generate_diagnostics_icons_pil(target_box=(38, 26), scale=8)[0], dpr=1.0)
        self.pix_status_err = pil_to_qpixmap(p_err, dpr=4.0)
        self.pix_status_ok = pil_to_qpixmap(p_ok, dpr=4.0)
        self.pix_status_warn = pil_to_qpixmap(p_warn, dpr=4.0)
        self.pix_gear_act = pil_to_qpixmap(p_gear_a, dpr=4.0)
        self.pix_gear_inact = pil_to_qpixmap(p_gear_i, dpr=4.0)
        self.pix_info_act = pil_to_qpixmap(p_info_a, dpr=4.0)
        self.pix_info_inact = pil_to_qpixmap(p_info_i, dpr=4.0)

        self.icon_reload = QIcon()
        self.icon_reload.addPixmap(pil_to_qpixmap(p_rel_a, dpr=4.0), QIcon.Mode.Normal, QIcon.State.Off)
        self.icon_reload.addPixmap(pil_to_qpixmap(p_rel_d, dpr=4.0), QIcon.Mode.Disabled, QIcon.State.Off)

        self.icon_more = QIcon()
        self.icon_more.addPixmap(pil_to_qpixmap(p_more_n, dpr=4.0), QIcon.Mode.Normal, QIcon.State.Off)
        self.icon_more.addPixmap(pil_to_qpixmap(p_more_h, dpr=4.0), QIcon.Mode.Active, QIcon.State.Off)

    def _setup_palette(self) -> None:
        pal = build_app_palette(dark_mode=False)
        self.setPalette(pal)
        app = QApplication.instance()
        if app is not None:
            app.setPalette(pal)

    def _setup_style(self) -> None:
        arrow_url = get_dropdown_arrow_url(ICON_ARROW_DOWN_PATH, dark_mode=False)
        self.setStyleSheet(build_main_stylesheet(self.font_body, self.font_heading, arrow_url, dark_mode=False))

    def _refresh_combobox_views(self) -> None:
        popup_css = (
            f"background-color: {PALETTE['bg_popup']}; color: {PALETTE['text_main']}; "
            f"selection-background-color: {PALETTE['ps_blue']}; selection-color: #FFFFFF;"
        )
        for cb in self.findChildren(QComboBox):
            cb.view().setStyleSheet(popup_css)

    # =========================================================================
    # UI LAYOUT
    # root_stack: 0 = main shell (sidebar + components), 1 = full-window Settings page, 2 = no camera plugged in
    # stacked_view (inside the shell): pages in _PAGE_INDEX order
    # =========================================================================
    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)

        root_lay = QVBoxLayout(central)
        root_lay.setContentsMargins(0, 0, 0, 0)
        root_lay.setSpacing(0)

        self.root_stack = SlidingStackedWidget(central)
        root_lay.addWidget(self.root_stack)

        # Root view 0: main application shell (sidebar + component pages)
        self.main_shell = QWidget(self.root_stack)
        shell_lay = QHBoxLayout(self.main_shell)
        shell_lay.setContentsMargins(0, 0, 0, 0)
        shell_lay.setSpacing(0)

        shell_lay.addWidget(self._build_sidebar(self.main_shell))

        content = QWidget(self.main_shell)
        content_lay = QVBoxLayout(content)
        content_lay.setContentsMargins(24, 18, 24, 16)
        content_lay.setSpacing(10)

        self.stacked_view = SlidingStackedWidget(content)

        self.preview_page = PreviewPage(
            self.stacked_view,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            on_retry_preview=self._on_retry_preview,
            on_preset_changed=self._on_preview_preset_changed,
            on_eye_changed=self._on_preview_eye_changed,
            on_led_toggled=self._on_preview_led_toggled,
        )

        self.body_page = BodyPage(
            self.stacked_view,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            on_retry=self._on_retry_body,
            on_display_option_changed=self._on_body_display_option_changed,
        )

        self.room_page = RoomPage(
            self.stacked_view,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            on_retry=self._on_retry_body,
        )

        self.diagnostics_page = DiagnosticsPage(
            self.stacked_view,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            backend_factory=self._backend_factory,
            probe=self._diagnostics_probe,
        )

        self._pages: dict[str, QWidget] = {
            "preview": self.preview_page,
            "body": self.body_page,
            "room": self.room_page,
            "diagnostics": self.diagnostics_page,
        }
        for page_id in sorted(_PAGE_INDEX, key=_PAGE_INDEX.__getitem__):
            self.stacked_view.addWidget(self._pages[page_id])
        content_lay.addWidget(self.stacked_view, stretch=1)
        shell_lay.addWidget(content, stretch=1)
        self.root_stack.addWidget(self.main_shell)

        # Root view 1: full-window Settings page (General = read-only driver status, About)
        self.settings_page = SettingsPage(
            self.root_stack,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            on_back=self._close_settings_page,
            on_refresh=lambda: self._probe_status_async(use_cache=False),
        )
        self.settings_page.set_icons(
            pix_ok=self.pix_status_ok,
            pix_warn=self.pix_status_warn,
            pix_err=self.pix_status_err,
            icon_reload=self.icon_reload,
            pix_gear_act=self.pix_gear_act,
            pix_gear_inact=self.pix_gear_inact,
            pix_info_act=self.pix_info_act,
            pix_info_inact=self.pix_info_inact,
        )
        self.root_stack.addWidget(self.settings_page)

        # Root view 2: what fills the window while no camera is plugged in
        self.no_camera_page = NoCameraPage(
            self.root_stack,
            pix_diagnostics=self.pix_diag_big,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
        )
        self.root_stack.addWidget(self.no_camera_page)
        self.root_stack.setCurrentIndex(_ROOT_SHELL)

        self._refresh_combobox_views()

    def _build_sidebar(self, parent: QWidget) -> QFrame:
        self.sidebar_frame = QFrame(parent)
        self.sidebar_frame.setObjectName("sidebar")
        self.sidebar_frame.setFixedWidth(256)

        lay = QVBoxLayout(self.sidebar_frame)
        lay.setContentsMargins(18, 20, 18, 16)
        lay.setSpacing(0)

        self.lbl_brand = QLabel("LPSCam SDK", self.sidebar_frame)
        lay.addWidget(self.lbl_brand)
        lay.addSpacing(2)

        self.lbl_brand_sub = QLabel("for PlayStation©Camera", self.sidebar_frame)
        lay.addWidget(self.lbl_brand_sub)
        lay.addSpacing(12)

        self.sidebar_div = QFrame(self.sidebar_frame)
        self.sidebar_div.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(self.sidebar_div)
        lay.addSpacing(14)

        self.lbl_nav_hdr = QLabel("Components", self.sidebar_frame)
        lay.addWidget(self.lbl_nav_hdr)
        lay.addSpacing(8)

        self._nav_cards: dict[str, DeviceNavCard] = {}
        for page_id, title, subtitle, pix_act, pix_inact in (
            ("preview", "Camera Preview", "Instant Live Video", self.pix_cam_act, self.pix_cam_inact),
            ("body", "Body Tracking", "Skeleton & Silhouette", self.pix_body_act, self.pix_body_inact),
            ("room", "Room Setup", "Where to Stand", self.pix_room_act, self.pix_room_inact),
            ("diagnostics", "Diagnostics", "One-Click Check", self.pix_diag_act, self.pix_diag_inact),
        ):
            card = DeviceNavCard(title, subtitle, self.font_heading, self.font_body, self.sidebar_frame)
            card.set_icons(pix_act, pix_inact)
            card.clicked.connect(lambda pid=page_id: self.switch_page(pid))
            lay.addWidget(card)
            lay.addSpacing(7)
            self._nav_cards[page_id] = card
        self.card_preview = self._nav_cards["preview"]
        self.card_body = self._nav_cards["body"]
        self.card_room = self._nav_cards["room"]
        self.card_diagnostics = self._nav_cards["diagnostics"]

        lay.addStretch()

        self.btn_camera = QPushButton("Turn Camera Off", self.sidebar_frame)
        self.btn_camera.setProperty("class", "btn_secondary")
        self.btn_camera.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_camera.setToolTip("Only for this window: a game that is using the camera keeps it")
        self.btn_camera.clicked.connect(lambda: self.set_camera_on(not self._camera_on))
        lay.addWidget(self.btn_camera)
        lay.addSpacing(12)

        self.sidebar_footer_div = QFrame(self.sidebar_frame)
        self.sidebar_footer_div.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(self.sidebar_footer_div)
        lay.addSpacing(12)

        self.sidebar_footer_row = QHBoxLayout()
        self.sidebar_footer_row.setContentsMargins(0, 0, 0, 0)
        self.sidebar_footer_row.setSpacing(6)

        self.lbl_version = QLabel(VERSION_STRING, self.sidebar_frame)
        self.lbl_version.setContentsMargins(4, 0, 0, 0)

        self.btn_settings_menu = QToolButton(self.sidebar_frame)
        self.btn_settings_menu.setObjectName("sidebarSettingsButton")
        self.btn_settings_menu.setIcon(self.icon_more)
        self.btn_settings_menu.setIconSize(QSize(18, 18))
        self.btn_settings_menu.setFixedSize(28, 28)
        self.btn_settings_menu.setAutoRaise(True)
        self.btn_settings_menu.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_settings_menu.setToolTip("Settings")
        self.btn_settings_menu.setAccessibleName("Settings")
        self.btn_settings_menu.clicked.connect(lambda: self._open_settings_page("general"))

        self.sidebar_footer_row.addWidget(self.lbl_version, 1, Qt.AlignmentFlag.AlignVCenter)
        self.sidebar_footer_row.addWidget(self.btn_settings_menu, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addLayout(self.sidebar_footer_row)

        self._style_sidebar()
        return self.sidebar_frame

    def _style_sidebar(self) -> None:
        self.lbl_brand.setStyleSheet(
            f"font-family: '{self.font_title}'; font-size: 20px; font-weight: 600; "
            f"color: {PALETTE['ps_blue']}; background: transparent;"
        )
        self.lbl_brand_sub.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: 500; "
            f"color: {PALETTE['text_muted']}; background: transparent;"
        )
        div_css = f"background-color: {PALETTE['border_subtle']}; max-height: 1px; border: none;"
        self.sidebar_div.setStyleSheet(div_css)
        self.sidebar_footer_div.setStyleSheet(div_css)
        self.lbl_nav_hdr.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 10px; font-weight: 600; letter-spacing: 0.3px; "
            f"color: {PALETTE['text_dim']}; background: transparent; padding-left: 6px;"
        )
        self.lbl_version.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 10.5px; "
            f"color: {PALETTE['text_dim']}; background: transparent;"
        )
        self.btn_settings_menu.setStyleSheet(
            "QToolButton#sidebarSettingsButton { background: transparent; border: none; border-radius: 8px; }"
            f"QToolButton#sidebarSettingsButton:hover {{ background-color: {PALETTE['btn_sec_hover']}; }}"
            f"QToolButton#sidebarSettingsButton:pressed {{ background-color: {PALETTE['btn_sec_pressed']}; }}"
        )

    def _connect_signals(self) -> None:
        self.status_ready_signal.connect(self._on_status_ready)
        self.preview_start_done_signal.connect(self._on_preview_start_done)
        self.body_start_done_signal.connect(self._on_body_start_done)
        self.led_done_signal.connect(self._on_led_done)
        self.diagnostics_page.camera_released.connect(self._maybe_auto_start_stream)
        self.diagnostics_page.back_requested.connect(self._leave_diagnostics)
        self.no_camera_page.diagnostics_requested.connect(self._open_diagnostics_without_camera)

    # =========================================================================
    # NO CAMERA PLUGGED IN
    # =========================================================================
    @staticmethod
    def _first_look() -> str:
        """The state of the camera before the window is on the screen (some milliseconds), so it opens on the right page."""
        try:
            return str(PS4UsbDevice.probe_hardware_status().get("state") or "DISCONNECTED")
        except Exception:
            return "DISCONNECTED"

    def _is_camera_gone(self, state: str, before: str) -> bool:
        """`before` is the state of the previous probe ("" for the first one)."""
        if state != "DISCONNECTED":
            return False
        now = time.monotonic()
        if before and before != state:
            self._gone_at = now + (_BOOT_GAP_S if before == "BOOTLOADER_UPLOADING" else _UNPLUGGED_S)
        return self._no_camera or now >= self._gone_at

    def _set_no_camera(self, no_camera: bool) -> None:
        if no_camera == self._no_camera:
            return

        def change() -> None:
            self._no_camera = no_camera
            self._sync_root_view()

        if self._settings_open:
            change()
        elif self._active_page == "diagnostics":  # it stays, only the sidebar comes or goes
            self.root_stack.slide_over(change, from_right=no_camera, distance=self.sidebar_frame.minimumWidth())
        else:
            self.root_stack.slide_over(change, from_right=not no_camera)

    def _open_diagnostics_without_camera(self) -> None:
        def change() -> None:
            self.switch_page("diagnostics", animate=False)
            self.diagnostics_page.setFocus(Qt.FocusReason.OtherFocusReason)  # Esc goes back

        self.root_stack.slide_over(change, from_right=True)

    def _leave_diagnostics(self) -> None:
        """Back to the page for a missing camera. With a camera the sidebar does this."""
        if self._no_camera and self._active_page == "diagnostics" and not self._settings_open:
            self.root_stack.slide_over(lambda: self.switch_page(self._last_component, animate=False), from_right=False)

    def _sync_root_view(self) -> None:
        """Without a camera the window has no components to offer: NoCameraPage, or Diagnostics without the sidebar."""
        diagnostics_alone = self._no_camera and self._active_page == "diagnostics"
        self.sidebar_frame.setVisible(not diagnostics_alone)
        self.diagnostics_page.btn_back.setVisible(diagnostics_alone)
        self._allow_full_check()
        if self._settings_open:
            return  # decided when it closes
        index = _ROOT_NO_CAMERA if self._no_camera and not diagnostics_alone else _ROOT_SHELL
        if index == self.root_stack.currentIndex():
            return
        self.root_stack.setCurrentIndex(index)
        if index == _ROOT_NO_CAMERA:
            self.no_camera_page.setFocus(Qt.FocusReason.OtherFocusReason)

    def _allow_full_check(self) -> None:
        """Off: the full check would turn the camera on. Without one it opens nothing, and "Turn Camera On" is not there."""
        self.diagnostics_page.set_camera_allowed(self._camera_on or self._no_camera)
        self.no_camera_page.set_opens_by_itself(self._camera_on)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape and self._no_camera and self._active_page == "diagnostics":
            self._leave_diagnostics()
            return
        super().keyPressEvent(event)

    # =========================================================================
    # FULL-WINDOW SETTINGS PAGE (General = read-only driver status, About)
    # =========================================================================
    def _open_settings_page(self, tab_id: str = "general") -> None:
        """Slides the whole window (sidebar included) to the Settings page.

        The camera backend and body tracking stay up; only the frame polling timer pauses, since
        neither the preview nor the body canvas is visible behind the Settings page.
        """
        if self._is_closing:
            return
        self.settings_page.switch_tab(tab_id, animate=False)
        if not self._settings_open:
            self._settings_open = True
            self.timer_preview.stop()
            self._stop_depth_view()
            self.root_stack.slide_to_index(_ROOT_SETTINGS)
        self.settings_page.setFocus(Qt.FocusReason.OtherFocusReason)
        self._probe_status_async(use_cache=False)

    def _close_settings_page(self) -> None:
        """Slides back from Settings to the main shell, on the page that was open before."""
        if not self._settings_open:
            return
        if self._no_camera and self._active_page != "diagnostics":  # unplugged in the meantime
            self._settings_open = False
            self.root_stack.slide_over(self._sync_root_view, from_right=False)
        else:
            self._settings_open = False
            self.root_stack.slide_to_index(_ROOT_SHELL)
        if self._is_closing:
            return
        self._resume_polling()

    def _reset_fps(self) -> None:
        now = time.monotonic()
        self._fps_frames = self._body_fps_frames = 0
        self._fps_t0 = self._body_fps_t0 = now
        self._last_data_t = now
        self._no_data_shown = False

    def _note_data(self, arrived: bool) -> None:
        """
        A stream that goes quiet must not keep saying "Live": after 2 s the page says so, and after 6 s the session is
        opened again (what docs/C_API.md tells every app to do).
        """
        now = time.monotonic()
        if arrived:
            self._last_data_t = now
            if self._no_data_shown:
                self._no_data_shown = False
                self._sync_depth_view()
        elif now - self._last_data_t > _RESTART_AFTER_S:
            self.stop_preview()
            self.start_preview()
        elif now - self._last_data_t > _NO_DATA_AFTER_S and not self._no_data_shown:
            self._no_data_shown = True
            text = ("No Picture From the Camera", "Trying again. If this stays, use another USB 3.0 port or open Diagnostics.")
            if self._active_page == "preview":
                self.preview_page.pill_stream.set_tone("warn", "No picture")
                self.preview_page.canvas.clear_frame(*text)
            else:
                self._last_body_frame = self._last_body_mask = self._last_kinect_frame = None
                self._body_view.set_starting_state(text[1])
                self._sync_depth_view()   # without the silhouette the room points would learn the player

    def _resume_polling(self) -> None:
        if self._backend is not None and not self.timer_preview.isActive():
            self._reset_fps()
            self._body_canvas_dirty = True
            self.timer_preview.start(16)
        self._sync_depth_view()

    def changeEvent(self, event) -> None:
        """Minimized: nothing to draw, and no body tracking for a window nobody sees (the camera stays open)."""
        super().changeEvent(event)
        if event.type() != QEvent.Type.WindowStateChange or self._is_closing:
            return
        if self.isMinimized():
            self.timer_preview.stop()
            self._stop_depth_view()
            if self._body_tracking_active:
                self._disable_body_tracking()
                self._body_view.set_starting_state()
        elif not self._settings_open:
            self._resume_polling()
            self._maybe_enable_body_tracking()

    # =========================================================================
    # NAVIGATION
    # =========================================================================
    def switch_page(self, page_id: str, animate: bool = True) -> None:
        target = page_id if page_id in _PAGE_INDEX else "preview"
        idx = _PAGE_INDEX[target]
        prev_page = self._active_page
        self._active_page = target
        if target != "diagnostics":
            self._last_component = target

        for pid, card in self._nav_cards.items():
            card.set_active(pid == target)
        if animate:
            self.stacked_view.slide_to_index(idx)
        else:
            self.stacked_view.finish_slide()
            self.stacked_view.setCurrentIndex(idx)
        self._sync_root_view()

        if target not in _BODY_PAGES:
            if prev_page in _BODY_PAGES:
                self._disable_body_tracking()
        elif prev_page != target:
            if self._body_tracking_active:
                self._body_view.set_active_state(True)  # Body Tracking <-> Room Setup: the session goes on
                self._body_canvas_dirty = True
            elif self._is_starting_preview or self._is_starting_body:
                self._body_view.set_starting_state()
        if prev_page == "diagnostics" and target != "diagnostics":
            self.diagnostics_page.cancel()  # a running test gives the camera back through camera_released

        if target == "diagnostics":
            if self._backend is not None or self._is_starting_preview:
                self.stop_preview()
            self.diagnostics_page.enter()
        elif target == "preview":
            self._preview_failed_once = False
            if self._backend is not None:
                # Restore selected eye in case Body Tracking locked it to right eye
                try:
                    self._backend.set_eye(self.preview_page.current_eye())  # type: ignore[attr-defined]
                except Exception:
                    pass
                self._reset_fps()
            else:
                self._maybe_auto_start_stream()
        else:  # Body Tracking or Room Setup
            self._preview_failed_once = False
            self._body_failed_once = False
            if self._backend is not None:
                try:
                    self._backend.set_eye("right")  # type: ignore[attr-defined]
                except Exception:
                    pass
                self._maybe_enable_body_tracking()
            else:
                self._maybe_auto_start_stream()
        self._sync_depth_view()

    @property
    def _body_view(self):
        """The page that shows body tracking now (BodyPage or RoomPage: same state calls)."""
        return self.room_page if self._active_page == "room" else self.body_page

    # =========================================================================
    # HARDWARE & DRIVER PROBE
    # =========================================================================
    def _probe_status_async(self, use_cache: bool = True) -> None:
        if self._is_closing or self._is_probing:
            return
        self._is_probing = True

        def _worker():
            try:
                hw = PS4UsbDevice.probe_hardware_status()
                drv = PS4DriverInstaller.get_driver_install_info(use_cache=use_cache)
            except Exception as exc:
                hw = {"state": "DISCONNECTED", "error": str(exc)}
                drv = {"installed": False, "is_own": False, "status_label": f"Probe error ({exc})"}
            if not self._is_closing:
                try:
                    self.status_ready_signal.emit(hw, drv)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="LPSCamStatusProbe", daemon=True).start()

    @Slot(dict, dict)
    def _on_status_ready(self, hw_status: dict, drv_info: dict) -> None:
        self._is_probing = False
        if self._is_closing:
            return
        self._hw_status = dict(hw_status or {})
        self._drv_info = dict(drv_info or {})
        state = str(self._hw_status.get("state") or "DISCONNECTED")
        # Plugging in: the camera goes away and comes back once its firmware is loaded. While a start is waiting for it,
        # only a second probe in a row makes it a problem.
        before, self._last_probe_state = self._last_probe_state, state
        seen_before, gone = before == state, self._is_camera_gone(state, before)
        if self._is_starting_preview and state in ("DISCONNECTED", "DRIVER_MISSING") and not seen_before:
            return

        self.settings_page.update_status(self._hw_status, self._drv_info)
        self._show_hardware_state()
        self._set_no_camera(gone)
        if gone or state != "DISCONNECTED":
            self.diagnostics_page.set_camera_state(state, on_screen=self._active_page == "diagnostics")

        if state == "DISCONNECTED":
            self._preview_failed_once = False
            self._body_failed_once = False
            if self._backend is not None or self._is_starting_preview:
                self.stop_preview()
        elif self._active_page in _CAMERA_PAGES:
            self._maybe_auto_start_stream()

    def _show_hardware_state(self) -> None:
        state = str(self._hw_status.get("state") or "DISCONNECTED")
        for page in (self.preview_page, self.body_page, self.room_page):
            page.set_hardware_state(state if self._camera_on else "OFF")

    def set_camera_on(self, on: bool) -> None:
        """
        Off: this window closes the camera and does not open it again by itself, on any page. LPSCamService turns the
        camera and its light off when no other program is using it.
        """
        if on == self._camera_on or self._is_closing:
            return
        self._camera_on = on
        self.btn_camera.setText("Turn Camera Off" if on else "Turn Camera On")
        self._preview_failed_once = self._body_failed_once = False
        if not on:
            self.stop_preview()
        self._allow_full_check()
        self._show_hardware_state()
        self._maybe_auto_start_stream()

    # =========================================================================
    # INSTANT AUTO-STARTING STREAM & ON-DEMAND BODY TRACKING
    # =========================================================================
    def _maybe_auto_start_stream(self) -> None:
        if not self._camera_on or self._is_closing or self._active_page not in _CAMERA_PAGES or self.diagnostics_page.is_camera_busy():
            return
        if self._backend is not None:
            if self._active_page in _BODY_PAGES:
                self._maybe_enable_body_tracking()
            return
        if self._is_starting_preview or self._preview_failed_once:
            return
        state = str(self._hw_status.get("state") or "DISCONNECTED")
        if state in ("READY", "BOOTLOADER_UPLOADING"):
            self.start_preview()

    def _on_retry_preview(self) -> None:
        self._preview_failed_once = False
        self.start_preview()

    def _on_retry_body(self) -> None:
        self._preview_failed_once = False
        self._body_failed_once = False
        if self._backend is None:
            self.start_preview()
        elif not getattr(self._backend, "via_service", True):  # opened without the service: only a new session finds it
            self.stop_preview()
            self.start_preview()
        else:
            self._maybe_enable_body_tracking()

    def start_preview(self) -> None:
        if not self._camera_on or self._is_closing or self._is_starting_preview or self._backend is not None:
            return
        self._is_starting_preview = True
        self._preview_generation += 1
        gen = self._preview_generation

        w, h, fps = self.preview_page.current_preset()
        eye = "right" if self._active_page in _BODY_PAGES else self.preview_page.current_eye()
        self.preview_page.set_starting_state(f"Starting PlayStation 4 Camera ({w}×{h} @ {fps} FPS)...")
        if self._active_page in _BODY_PAGES:
            self._body_view.set_starting_state("Connecting to PlayStation 4 Camera...")

        previous = self._preview_worker

        def _worker():
            if previous is not None and previous.is_alive():
                previous.join(20.0)  # two quick changes of quality: one start at a time, the last one wins
            if gen != self._preview_generation:
                return
            backend = self._backend_factory(
                target_w=w,
                target_h=h,
                target_fps=fps,
                eye=eye,
                auto_reconnect=True,
                anti_motion_blur=True,
            )
            self._starting_backend = backend
            ok = False
            err = ""
            try:
                ok = bool(backend.start())  # type: ignore[attr-defined]
                if not ok:
                    why = str(getattr(backend, "last_error", "") or "")
                    err = (f"{why[0].upper()}{why[1:]}. " if why else "") + (
                        "Make sure your PlayStation 4 Camera is plugged into a USB 3.0 port and not in use by "
                        "another application."
                    )
            except Exception as exc:
                err = f"Camera error: {exc}"

            # Early-out only: the authoritative staleness check and the self._backend assignment happen on
            # the UI thread in _on_preview_start_done (the worker never writes self._backend).
            stale = (
                self._is_closing
                or (gen != self._preview_generation)
                or (self._active_page not in _CAMERA_PAGES)
            )
            handoff: Optional[object] = backend
            if not ok or stale:
                _stop_backend_quietly(backend)
                handoff = None
                ok = False

            if self._is_closing:
                if handoff is not None:
                    _stop_backend_quietly(handoff)
                return
            try:
                self.preview_start_done_signal.emit(gen, ok, err, handoff)
            except RuntimeError:
                if handoff is not None:
                    _stop_backend_quietly(handoff)

        th = threading.Thread(target=_worker, name="LPSCamPreviewStart", daemon=True)
        self._preview_worker = th
        th.start()

    @Slot(int, bool, str, object)
    def _on_preview_start_done(self, gen: int, ok: bool, err: str, backend: object = None) -> None:
        if gen != self._preview_generation:
            # Superseded start (stop_preview / preset change ran meanwhile): release the orphan off the UI thread.
            if backend is not None:
                self._stop_backend_async(backend)
            return
        self._is_starting_preview = False
        if self._is_closing or self._active_page not in _CAMERA_PAGES:
            if backend is not None:
                if self._is_closing:
                    _stop_backend_quietly(backend)
                else:
                    self._stop_backend_async(backend)
            self.stop_preview()
            return
        if ok and backend is not None:
            if self._backend is not None and self._backend is not backend:
                self._stop_backend_async(self._backend)
            self._backend = backend
        if not ok or self._backend is None:
            self._preview_failed_once = True
            self.preview_page.set_streaming_state(False, status_text="Unavailable", error_text=err)
            if self._active_page in _BODY_PAGES:
                self._body_view.set_active_state(False, error_text=err)
            return
        try:  # the page may have changed while the camera was starting
            eye = "right" if self._active_page in _BODY_PAGES else self.preview_page.current_eye()
            self._backend.set_eye(eye)  # type: ignore[attr-defined]
        except Exception:
            pass

        self._reset_fps()
        self._fps_display = 0.0
        usb_dev = getattr(self._backend, "usb_dev", None)
        self.preview_page.chk_led.blockSignals(True)
        self.preview_page.chk_led.setChecked(bool(getattr(usb_dev, "led_on", True)))
        self.preview_page.chk_led.blockSignals(False)
        self.preview_page.set_streaming_state(True, status_text="Live")
        if not self._settings_open and not self.isMinimized():
            self.timer_preview.start(16)  # otherwise _close_settings_page / changeEvent starts it

        if self._active_page in _BODY_PAGES:
            self._maybe_enable_body_tracking()
        self._sync_depth_view()

    def _maybe_enable_body_tracking(self) -> None:
        if (
            self._is_closing
            or self.isMinimized()
            or self._active_page not in _BODY_PAGES
            or self._backend is None
            or self._body_tracking_active
            or self._is_starting_body
            or self._body_failed_once
        ):
            return
        if not hasattr(self._backend, "enable_body_tracking"):
            self._body_failed_once = True
            self._body_view.set_active_state(
                False,
                error_text="Body Tracking requires LPSCamService (run LPSCam SDK Setup to install it, or start LPSCamService.exe).",
            )
            return

        self._is_starting_body = True
        gen = self._preview_generation
        backend = self._backend
        self._body_view.set_starting_state("Initializing ONNX Runtime (DirectML / CPU)...")

        def _job():
            ok = False
            err = ""
            try:
                ok = bool(backend.enable_body_tracking(True))  # type: ignore[attr-defined]
                if not ok:
                    err = (
                        "Body Tracking requires LPSCamService with onnxruntime.dll and pose_landmark_full.onnx "
                        "installed."
                    )
            except Exception as exc:
                err = f"Body Tracking error: {exc}"
            if not self._is_closing:
                try:
                    self.body_start_done_signal.emit(gen, ok, err, backend)
                except RuntimeError:
                    pass

        self._submit_body_command(_job)

    def _submit_body_command(self, job: Callable[[], None]) -> None:
        """Runs a blocking body-tracking pipe call on the FIFO worker (enable/disable order is preserved)."""
        self._body_cmd_queue.put(job)
        th = self._body_worker
        if th is None or not th.is_alive():
            th = threading.Thread(target=self._body_command_loop, name="LPSCamBodyControl", daemon=True)
            self._body_worker = th
            th.start()

    def _body_command_loop(self) -> None:
        while True:
            job = self._body_cmd_queue.get()
            if job is None:
                return
            try:
                job()
            except Exception:
                pass

    def _request_body_tracking_off(self, backend: object) -> None:
        def _job():
            try:
                backend.enable_body_tracking(False)  # type: ignore[attr-defined]
            except Exception:
                pass

        self._submit_body_command(_job)

    @staticmethod
    def _stop_backend_async(backend: object) -> None:
        threading.Thread(
            target=_stop_backend_quietly, args=(backend,), name="LPSCamBackendStop", daemon=True
        ).start()

    @Slot(int, bool, str, object)
    def _on_body_start_done(self, gen: int, ok: bool, err: str, backend: object = None) -> None:
        if gen != self._preview_generation:
            # Stale job: stop_preview already stopped that backend (LPSCam_Close releases its body
            # refcount), and a newer enable may be in flight, so leave _is_starting_body alone.
            return
        self._is_starting_body = False
        if self._is_closing or self._active_page not in _BODY_PAGES or self.isMinimized():
            if ok and not self._is_closing and backend is not None and backend is self._backend:
                self._request_body_tracking_off(backend)
            return
        if not ok:
            self._body_failed_once = True
            self._body_tracking_active = False
            self._body_view.set_active_state(False, error_text=err)
            return
        self._body_tracking_active = True
        self._reset_fps()
        self._last_body_frame = None
        self._last_body_mask = None
        self._body_fps_display = 0.0
        self._body_canvas_dirty = True
        self._body_view.set_active_state(True)
        if self._active_page == "body":
            self._render_body_view()
        self._sync_depth_view()

    def _on_body_display_option_changed(self) -> None:
        if self._active_page == "body" and self._body_tracking_active:
            self._sync_depth_view()
            self._body_canvas_dirty = True
            if not self.body_page.is_3d():  # a drag sends more events than frames: the timer draws the 3D view
                self._render_body_view()

    def _render_body_3d(self) -> None:
        kf = self._last_kinect_frame
        if not getattr(self._backend, "supports_kinect_bodies", False):
            badge = "3D · needs PSCamera10.dll with API v3 (update LPSCam SDK)"
        elif not (kf or {}).get("bodies"):
            badge = "3D · step in front of the camera"
        else:
            badge = f"3D · {self._body_fps_display:.1f} FPS · drag to turn"
        self.body_page.canvas.set_frame_bgr(self.body_page.render_3d(kf, self._room_points), badge_text=badge)

    def _render_body_view(self) -> None:
        if self._no_data_shown:   # the message stays until a body frame arrives
            return
        if self.body_page.is_3d():
            self._render_body_3d()
            return
        rendered = render_body_canvas(
            self._last_body_frame,
            self._last_body_mask,
            width=640,
            height=400,
            show_skeleton=self.body_page.show_skeleton_enabled(),
            show_silhouette=self.body_page.show_silhouette_enabled(),
            show_depth_radar=self.body_page.show_depth_radar_enabled(),
            mirror=self.body_page.is_mirror_enabled(),
        )
        bf = self._last_body_frame or {}
        engine = "SKALITZ" if bf.get("skalitz_active") else "BODY"
        prov = bf.get("provider", "ONNX")
        ms = float(bf.get("inference_ms", 0.0))
        bodies = bf.get("bodies") or []
        d_tag = " · STEREO" if any(b.get("depth_source") == "Stereo" for b in bodies) else ""
        badge = f"{engine} · {prov} · {ms:.1f} ms · {self._body_fps_display:.1f} FPS{d_tag}"
        self.body_page.canvas.set_frame_bgr(rendered, badge_text=badge)

    def _disable_body_tracking(self, *, closing: bool = False, notify_backend: bool = True) -> None:
        self._is_starting_body = False
        self._last_body_frame = None
        self._last_body_mask = None
        self._last_kinect_frame = None
        self._body_canvas_dirty = False
        was_active = self._body_tracking_active
        self._body_tracking_active = False
        backend = self._backend
        if (
            notify_backend
            and not closing
            and was_active
            and backend is not None
            and hasattr(backend, "enable_body_tracking")
        ):
            self._request_body_tracking_off(backend)
        if not closing:
            self.body_page.set_active_state(False)
            self.room_page.set_active_state(False)

    def stop_preview(self, *, closing: bool = False) -> None:
        self._preview_generation += 1
        self.timer_preview.stop()
        self._stop_depth_view()
        self._is_starting_preview = False
        starting, self._starting_backend = self._starting_backend, None
        if starting is not None and starting is not self._backend and hasattr(starting, "cancel_start"):
            starting.cancel_start()  # it may be waiting for the service
        # backend.stop() (LPSCam_Close) already releases the service-side body refcount, so no extra
        # ENABLE_BODY(0) pipe call is queued here.
        self._disable_body_tracking(closing=closing, notify_backend=False)
        backend = self._backend
        self._backend = None
        if backend is not None:
            try:
                backend.stop()  # type: ignore[attr-defined]
            except Exception:
                pass
        if not closing:
            self.preview_page.set_streaming_state(False, status_text="Waiting")

    def _on_preview_preset_changed(self, _w: int, _h: int, _fps: int) -> None:
        if self._active_page == "preview" and (self._backend is not None or self._is_starting_preview):
            self.stop_preview()
            self._preview_failed_once = False
            self.start_preview()

    def _on_preview_eye_changed(self, eye: str) -> None:
        if self._backend is not None and self._active_page == "preview":
            try:
                self._backend.set_eye(eye)  # type: ignore[attr-defined]
            except Exception:
                pass
            self._sync_depth_view()

    def _wanted_depth_view(self) -> str:
        if self._is_closing or self._settings_open or self.isMinimized() or not hasattr(self._backend, "read_stereo_frames"):
            return ""
        if self._active_page == "preview" and self.preview_page.is_depth_view():
            return "map"
        if self._active_page == "body" and self._body_tracking_active and not self._no_data_shown and self.body_page.show_room_points():
            return "room"
        return ""

    def _sync_depth_view(self) -> None:
        """Runs the depth worker only while a page shows what it computes."""
        wanted = self._wanted_depth_view()
        if wanted == self._depth_kind:
            return
        self._stop_depth_view()
        self._depth_kind = wanted
        if wanted == "map":
            self._depth_worker = StereoDepthWorker(self._backend.read_stereo_frames)  # type: ignore[union-attr]
        elif wanted == "room":
            cloud = RoomCloud()

            def _points(right, left, v_offset) -> Optional[RoomPoints]:
                mask = self._last_body_mask   # None = not known yet who is in the picture
                return None if mask is None else cloud.update(right, left, v_offset or 0.0, mask)

            self._depth_worker = StereoDepthWorker(
                self._backend.read_stereo_frames,  # type: ignore[union-attr]
                rate_hz=5.0,
                compute=_points,
            )

    def _stop_depth_view(self) -> None:
        worker, self._depth_worker = self._depth_worker, None
        kind, self._depth_kind = self._depth_kind, ""
        self._room_points = None
        if worker is not None:
            worker.stop()
            if kind == "map":   # back to the video of one lens
                self._reset_fps()

    def _show_depth(self, result: dict) -> None:
        page = self.preview_page
        coverage, offset = result["coverage"], result["v_offset_px"]
        tone, verdict = lens_verdict(offset, result["brightness"], coverage)
        page.pill_stream.set_tone(tone, verdict)
        img = transform_preview_frame(
            colorize_depth(result["depth_m"]),
            mirror=page.is_mirror_enabled(),
            orientation_deg=page.current_orientation_deg(),
        )
        draw_depth_legend(img)
        page.canvas.set_frame_bgr(img, badge_text=f"DEPTH · {coverage * 100.0:.0f}% of the picture measured")

    def _on_preview_led_toggled(self, enabled: bool) -> None:
        backend = self._backend
        usb_dev = getattr(backend, "usb_dev", None) if backend is not None else None
        if usb_dev is None:
            return
        def _job() -> None:
            ok = bool(usb_dev.set_led(bool(enabled)))
            if not self._is_closing:
                try:
                    self.led_done_signal.emit(bool(enabled), ok)
                except RuntimeError:
                    pass  # the window is gone

        threading.Thread(target=_job, name="LPSCamLedToggle", daemon=True).start()

    @Slot(bool, bool)
    def _on_led_done(self, enabled: bool, ok: bool) -> None:
        """The camera refused: the switch goes back to what the light really does."""
        chk = self.preview_page.chk_led
        if not ok and chk.isChecked() == enabled:
            chk.blockSignals(True)
            chk.setChecked(not enabled)
            chk.blockSignals(False)

    def _poll_preview_frame(self) -> None:
        backend = self._backend
        if backend is None or self._is_closing:
            return

        if self._active_page == "room":
            self._poll_room(backend)
            return

        # Body Tracking tab: read ONLY body landmarks + 320x240 silhouette mask (zero RGB decoding)
        if self._active_page == "body":
            if not self._body_tracking_active or not hasattr(backend, "read_body_frame"):
                return
            updated = False
            bf = backend.read_body_frame(only_new=True)  # type: ignore[attr-defined]
            if bf is not None and self._no_data_shown:
                self.body_page.set_active_state(True)
            self._note_data(bf is not None)
            if not self._body_tracking_active:  # the session was just opened again
                return
            if bf is not None:
                self._last_body_frame = bf
                self.body_page.update_body_metrics(bf)
                self._body_fps_frames += 1
                now = time.monotonic()
                dt = now - self._body_fps_t0
                if dt >= 0.5:
                    self._body_fps_display = self._body_fps_frames / dt
                    self._body_fps_frames = 0
                    self._body_fps_t0 = now
                updated = True
            if self._poll_kinect_frame(backend, bf):
                updated = True
            mk = backend.read_silhouette_mask(only_new=True)  # type: ignore[attr-defined]
            if mk is not None:
                self._last_body_mask = mk
                updated = True
            points = self._depth_worker.take() if self._depth_worker is not None else None
            if points is not None:
                self._room_points = points
                updated = True
            if updated or self._body_canvas_dirty:
                self._body_canvas_dirty = False
                self._render_body_view()
            return

        if self._depth_worker is not None:
            result = self._depth_worker.take()
            self._note_data(result is not None)
            if result is not None:
                self._show_depth(result)
            return

        frame = backend.read_frame(only_new=True)  # type: ignore[attr-defined]
        self._note_data(frame is not None)
        if frame is None:
            return

        self._fps_frames += 1
        now = time.monotonic()
        dt = now - self._fps_t0
        if dt >= 0.5:
            self._fps_display = self._fps_frames / dt
            self._fps_frames = 0
            self._fps_t0 = now
            mode_tag = " · Service" if getattr(backend, "via_service", False) else ""
            w_act = getattr(backend, "actual_width", frame.shape[1])
            h_act = getattr(backend, "actual_height", frame.shape[0])
            self.preview_page.pill_stream.set_tone("ok", f"{self._fps_display:.1f} FPS · {w_act}×{h_act}{mode_tag}")

        disp = self.preview_page
        rendered = transform_preview_frame(
            frame,
            mirror=disp.is_mirror_enabled(),
            orientation_deg=disp.current_orientation_deg(),
        )
        eye_lbl = disp.current_eye().upper()
        badge = f"{eye_lbl} · {rendered.shape[1]}×{rendered.shape[0]} · {self._fps_display:.1f} FPS"
        disp.canvas.set_frame_bgr(rendered, badge_text=badge)

    def _poll_kinect_frame(self, backend: object, body_frame: Optional[dict]) -> bool:
        """Feeds the 3D view and the inspector, only while one of them is on. True with a new frame."""
        page = self.body_page
        if not page.needs_kinect_frames():
            self._last_kinect_frame = None
            return False
        kf = None
        if getattr(backend, "supports_kinect_bodies", False):
            kf = backend.read_kinect_frame(only_new=True)  # type: ignore[attr-defined]
        if kf is not None:
            self._last_kinect_frame = kf
        if page.inspector_enabled():
            now = time.monotonic()
            if body_frame is not None:
                page.inspector.add_body_frame(body_frame, now)
            page.inspector.set_kinect_frame(self._last_kinect_frame, now)
        return kf is not None

    def _poll_room(self, backend: object) -> None:
        """Room Setup: every new body frame, plus one picture per second for the light reading."""
        if not self._body_tracking_active or not hasattr(backend, "read_body_frame"):
            return
        bf = backend.read_body_frame(only_new=True)  # type: ignore[attr-defined]
        if bf is not None and self._no_data_shown:
            self.room_page.set_active_state(True)
        self._note_data(bf is not None)
        if not self._body_tracking_active:  # the session was just opened again
            return
        if bf is not None:
            self._last_body_frame = bf
            self.room_page.update_bodies(bf)
        now = time.monotonic()
        if now >= self._next_luma_t:
            frame = backend.read_frame(only_new=True)  # type: ignore[attr-defined]
            if frame is not None:
                self._next_luma_t = now + 1.0
                self.room_page.set_luma(frame_luma(frame))

    def closeEvent(self, event) -> None:
        self._is_closing = True
        if self.timer_probe is not None:
            self.timer_probe.stop()
        self.timer_preview.stop()
        for stack in (self.root_stack, self.stacked_view, self.settings_page):
            try:
                stack.stop_animation()
            except Exception:
                pass
        # Cancels any in-flight overlapped pipe I/O in PSCamera10.dll (<1ms) before closing
        self.stop_preview(closing=True)
        self.diagnostics_page.shutdown()
        self._body_cmd_queue.put(None)
        for th in (self._body_worker, self._preview_worker):
            if th is not None and th.is_alive():
                try:
                    th.join(timeout=0.5)
                except Exception:
                    pass
        event.accept()


def _stop_backend_quietly(backend: object) -> None:
    try:
        backend.stop()  # type: ignore[attr-defined]
    except Exception:
        pass


__all__ = ["LPSCamSDKWindow"]
