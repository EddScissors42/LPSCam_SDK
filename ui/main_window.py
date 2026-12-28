"""
Main PlayStation-Themed Qt 6 Window for LPSCam Camera Viewer (LPSCam SDK).
Features:
- Tab 0: Camera Preview (instant 60 FPS video, 0% AI/ONNX)
- Tab 1: Body Tracking (on-demand ONNX Runtime skeleton & silhouette via LPSCamService)
- Tab 2: Camera Driver (status, 1-click Install/Repair, clean Uninstall)
- Crisp PlayStation Light Mode with subtitle "for PlayStation©Camera"
"""
from __future__ import annotations

from pathlib import Path
import threading
import time
from typing import Callable, Optional

from PySide6.QtCore import QTimer, Signal, Slot
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from assets import ICON_APP_ICO_PATH, ICON_ARROW_DOWN_PATH, ICON_PSCAMERA_PATH
from lpscam_sdk import (
    PS4DriverInstaller,
    PS4FirmwareManager,
    PS4UsbDevice,
    create_camera_backend,
    open_in_shell,
)
from ui.icons import (
    generate_body_icons_pil,
    generate_driver_icons_pil,
    generate_pscam_icons_pil,
    generate_reload_icon_pil,
    generate_status_icons_pil,
    get_dropdown_arrow_url,
)
from ui.pages import BodyPage, DriverPage, PreviewPage
from ui.pages.body_page import render_body_canvas
from ui.pages.preview_page import transform_preview_frame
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
    "driver": 2,
}


class LPSCamSDKWindow(QMainWindow):
    """Primary window for LPSCam Camera Viewer (Camera Preview + Body Tracking + Camera Driver)."""

    status_ready_signal = Signal(dict, dict)
    driver_progress_signal = Signal(int, str)
    driver_action_done_signal = Signal(str, bool, str)
    preview_start_done_signal = Signal(int, bool, str)
    body_start_done_signal = Signal(int, bool, str)

    def __init__(
        self,
        parent=None,
        *,
        auto_poll: bool = True,
        initial_page: str = "preview",
        backend_factory: Callable[..., object] = create_camera_backend,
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
        self._is_closing = False
        self._is_probing = False
        self._is_starting_preview = False
        self._is_starting_body = False
        self._body_tracking_active = False
        self._preview_generation = 0
        self._preview_failed_once = False
        self._body_failed_once = False
        self._active_page = initial_page if initial_page in _PAGE_INDEX else "preview"
        self._hw_status: dict = {"state": "DISCONNECTED"}
        self._drv_info: dict = {}
        self._backend: Optional[object] = None
        self._preview_worker: Optional[threading.Thread] = None
        self._body_worker: Optional[threading.Thread] = None
        self._last_body_frame: Optional[dict] = None
        self._last_body_mask = None
        self._body_canvas_dirty = False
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
        p_drv_a, p_drv_i = generate_driver_icons_pil(target_box=(38, 26), scale=4, dark_mode=False)
        p_err, p_ok, p_warn = generate_status_icons_pil(size=(38, 38), scale=4, dark_mode=False)
        p_rel_a, p_rel_d = generate_reload_icon_pil(size=(15, 15), scale=4, dark_mode=False)

        self.pix_cam_act = pil_to_qpixmap(p_cam_a, dpr=4.0)
        self.pix_cam_inact = pil_to_qpixmap(p_cam_i, dpr=4.0)
        self.pix_body_act = pil_to_qpixmap(p_body_a, dpr=4.0)
        self.pix_body_inact = pil_to_qpixmap(p_body_i, dpr=4.0)
        self.pix_driver_act = pil_to_qpixmap(p_drv_a, dpr=4.0)
        self.pix_driver_inact = pil_to_qpixmap(p_drv_i, dpr=4.0)
        self.pix_status_err = pil_to_qpixmap(p_err, dpr=4.0)
        self.pix_status_ok = pil_to_qpixmap(p_ok, dpr=4.0)
        self.pix_status_warn = pil_to_qpixmap(p_warn, dpr=4.0)

        self.icon_reload = QIcon()
        self.icon_reload.addPixmap(pil_to_qpixmap(p_rel_a, dpr=4.0), QIcon.Mode.Normal, QIcon.State.Off)
        self.icon_reload.addPixmap(pil_to_qpixmap(p_rel_d, dpr=4.0), QIcon.Mode.Disabled, QIcon.State.Off)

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
    # UI LAYOUT (0 = CAMERA PREVIEW, 1 = BODY TRACKING, 2 = CAMERA DRIVER)
    # =========================================================================
    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)

        shell_lay = QHBoxLayout(central)
        shell_lay.setContentsMargins(0, 0, 0, 0)
        shell_lay.setSpacing(0)

        shell_lay.addWidget(self._build_sidebar(central))

        content = QWidget(central)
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
            on_open_driver_page=lambda: self.switch_page("driver"),
        )

        self.body_page = BodyPage(
            self.stacked_view,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            on_retry=self._on_retry_body,
            on_display_option_changed=self._on_body_display_option_changed,
        )

        self.driver_page = DriverPage(
            self.stacked_view,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            on_refresh=lambda: self._probe_status_async(use_cache=False),
            on_install_repair=self._on_install_repair_driver,
            on_uninstall=self._on_uninstall_driver,
            on_open_driver_folder=self._on_open_driver_folder,
        )
        self.driver_page.set_icons(self.pix_status_ok, self.pix_status_warn, self.pix_status_err, self.icon_reload)

        self.stacked_view.addWidget(self.preview_page)
        self.stacked_view.addWidget(self.body_page)
        self.stacked_view.addWidget(self.driver_page)
        content_lay.addWidget(self.stacked_view, stretch=1)
        shell_lay.addWidget(content, stretch=1)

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

        self.lbl_nav_hdr = QLabel("MENU", self.sidebar_frame)
        lay.addWidget(self.lbl_nav_hdr)
        lay.addSpacing(8)

        self.card_preview = DeviceNavCard(
            "Camera Preview", "Instant Live Video", self.font_heading, self.font_body, self.sidebar_frame
        )
        self.card_preview.set_icons(self.pix_cam_act, self.pix_cam_inact)
        self.card_preview.clicked.connect(lambda: self.switch_page("preview"))
        lay.addWidget(self.card_preview)
        lay.addSpacing(7)

        self.card_body = DeviceNavCard(
            "Body Tracking", "Skeleton & Silhouette", self.font_heading, self.font_body, self.sidebar_frame
        )
        self.card_body.set_icons(self.pix_body_act, self.pix_body_inact)
        self.card_body.clicked.connect(lambda: self.switch_page("body"))
        lay.addWidget(self.card_body)
        lay.addSpacing(7)

        self.card_driver = DeviceNavCard(
            "Camera Driver", "Status, Repair & Removal", self.font_heading, self.font_body, self.sidebar_frame
        )
        self.card_driver.set_icons(self.pix_driver_act, self.pix_driver_inact)
        self.card_driver.clicked.connect(lambda: self.switch_page("driver"))
        lay.addWidget(self.card_driver)

        lay.addStretch()

        self.sidebar_footer_div = QFrame(self.sidebar_frame)
        self.sidebar_footer_div.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(self.sidebar_footer_div)
        lay.addSpacing(12)

        self.lbl_version = QLabel(VERSION_STRING, self.sidebar_frame)
        self.lbl_version.setContentsMargins(4, 0, 0, 0)
        lay.addWidget(self.lbl_version)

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
            f"font-family: '{self.font_heading}'; font-size: 10px; font-weight: 600; letter-spacing: 0.8px; "
            f"color: {PALETTE['text_dim']}; background: transparent; padding-left: 6px;"
        )
        self.lbl_version.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 10.5px; "
            f"color: {PALETTE['text_dim']}; background: transparent;"
        )

    def _connect_signals(self) -> None:
        self.status_ready_signal.connect(self._on_status_ready)
        self.driver_progress_signal.connect(self._on_driver_progress)
        self.driver_action_done_signal.connect(self._on_driver_action_done)
        self.preview_start_done_signal.connect(self._on_preview_start_done)
        self.body_start_done_signal.connect(self._on_body_start_done)

    # =========================================================================
    # NAVIGATION
    # =========================================================================
    def switch_page(self, page_id: str, animate: bool = True) -> None:
        target = page_id if page_id in _PAGE_INDEX else "preview"
        idx = _PAGE_INDEX[target]
        prev_page = self._active_page
        self._active_page = target

        self.card_preview.set_active(idx == 0)
        self.card_body.set_active(idx == 1)
        self.card_driver.set_active(idx == 2)
        if animate:
            self.stacked_view.slide_to_index(idx)
        else:
            self.stacked_view.setCurrentIndex(idx)

        if prev_page == "body" and target != "body":
            self._disable_body_tracking()

        if target == "preview":
            self._preview_failed_once = False
            if self._backend is not None:
                # Restore selected eye in case Body Tracking locked it to right eye
                try:
                    self._backend.set_eye(self.preview_page.current_eye())  # type: ignore[attr-defined]
                except Exception:
                    pass
            else:
                self._maybe_auto_start_stream()
        elif target == "body":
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
        else:
            self.stop_preview()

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

        self.driver_page.update_status(self._hw_status, self._drv_info)
        self.preview_page.set_hardware_state(state)

        if state == "DISCONNECTED":
            self._preview_failed_once = False
            self._body_failed_once = False
            if self._backend is not None or self._is_starting_preview:
                self.stop_preview()
        elif self._active_page in ("preview", "body"):
            self._maybe_auto_start_stream()

    # =========================================================================
    # DRIVER MAINTENANCE
    # =========================================================================
    def _on_install_repair_driver(self) -> None:
        self.stop_preview()
        force = bool(self._drv_info.get("installed", False))
        self.driver_page.set_busy_driver(True, "Requesting Administrator permission (UAC)...")
        self.driver_page.set_progress(5, "Requesting Administrator permission (UAC)...")

        def _emit_prog(pct: int, step: str) -> None:
            if not self._is_closing:
                try:
                    self.driver_progress_signal.emit(int(pct), str(step))
                except RuntimeError:
                    pass

        def _worker():
            try:
                res = PS4DriverInstaller.install_or_repair_driver_detailed(
                    force_reinstall=force,
                    progress_callback=lambda p, s: _emit_prog(min(70, int(p * 0.70)), s),
                )
                ok = bool(res.get("ok", False))
                msg = str(res.get("message") or "")
                if not ok:
                    if not self._is_closing:
                        self.driver_action_done_signal.emit("install", False, msg or "Driver installation failed.")
                    return

                _emit_prog(75, "Preparing camera firmware...")
                fw = PS4FirmwareManager.ensure_firmware(allow_download=True)
                fw_note = ""
                if fw is None:
                    fw_note = (
                        "\n\nNote: The WinUSB driver is installed, but camera firmware could not be downloaded "
                        "(offline?). Connect to the internet once when opening Camera Preview."
                    )
                else:
                    _emit_prog(90, "Checking connected PlayStation 4 Camera...")
                    hw = PS4UsbDevice.probe_hardware_status()
                    if hw.get("state") == "BOOTLOADER_UPLOADING":
                        _emit_prog(94, "Initializing PlayStation 4 Camera...")
                        PS4FirmwareManager.upload_to_bootloader_device(allow_download=False, wait_reenumerate_s=5.0)

                _emit_prog(100, "Installation complete!")
                final_msg = "PlayStation 4 Camera WinUSB driver and firmware are installed and ready." + fw_note
                if not self._is_closing:
                    self.driver_action_done_signal.emit("install", True, final_msg)
            except Exception as exc:
                if not self._is_closing:
                    try:
                        self.driver_action_done_signal.emit("install", False, f"Driver setup error: {exc}")
                    except RuntimeError:
                        pass

        threading.Thread(target=_worker, name="LPSCamDriverSetup", daemon=True).start()

    def _on_uninstall_driver(self) -> None:
        reply = QMessageBox.question(
            self,
            "Uninstall PlayStation 4 Camera Driver",
            "Remove LPSCam's PlayStation 4 Camera driver package from Windows?\n\n"
            "Other USB devices and Windows system files will not be affected.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self.stop_preview()
        self.driver_page.set_busy_driver(True, "Removing driver package (UAC prompt may appear)...")
        self.driver_page.set_progress(25, "Removing driver package...")

        def _worker():
            try:
                ok, msg = PS4DriverInstaller.uninstall_own_driver()
            except Exception as exc:
                ok, msg = False, f"Uninstall error: {exc}"
            if not self._is_closing:
                try:
                    self.driver_action_done_signal.emit("uninstall", ok, msg)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="LPSCamDriverUninstall", daemon=True).start()

    @Slot(int, str)
    def _on_driver_progress(self, pct: int, step: str) -> None:
        if not self._is_closing:
            self.driver_page.set_progress(pct, step)

    @Slot(str, bool, str)
    def _on_driver_action_done(self, action: str, ok: bool, msg: str) -> None:
        if self._is_closing:
            return
        PS4DriverInstaller.invalidate_cache()
        self._probe_status_async(use_cache=False)
        self.driver_page.set_busy_driver(False)

        title = "PlayStation 4 Camera Driver" if action == "install" else "Uninstall Driver"
        if ok:
            QMessageBox.information(self, title, msg)
        else:
            QMessageBox.warning(self, title, msg)

    def _on_open_driver_folder(self) -> None:
        target = str(self._drv_info.get("driver_path") or "").strip()
        if not target or not Path(target).is_dir():
            QMessageBox.information(
                self, "Driver Folder Not Found", "No installed PlayStation 4 Camera driver folder was found yet."
            )
            return
        if not open_in_shell(target):
            QMessageBox.warning(self, "Open Folder", f"Could not open folder:\n{target}")

    # =========================================================================
    # INSTANT AUTO-STARTING STREAM & ON-DEMAND BODY TRACKING
    # =========================================================================
    def _maybe_auto_start_stream(self) -> None:
        if self._is_closing or self._active_page not in ("preview", "body"):
            return
        if self._backend is not None:
            if self._active_page == "body":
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
        else:
            self._maybe_enable_body_tracking()

    def start_preview(self) -> None:
        if self._is_closing or self._is_starting_preview or self._backend is not None:
            return
        self._is_starting_preview = True
        self._preview_generation += 1
        gen = self._preview_generation

        w, h, fps = self.preview_page.current_preset()
        eye = "right" if self._active_page == "body" else self.preview_page.current_eye()
        self.preview_page.set_starting_state(f"Starting PlayStation 4 Camera ({w}×{h} @ {fps} FPS)...")
        if self._active_page == "body":
            self.body_page.set_starting_state("Connecting to PlayStation 4 Camera...")

        def _worker():
            backend = self._backend_factory(
                target_w=w,
                target_h=h,
                target_fps=fps,
                eye=eye,
                auto_reconnect=True,
                anti_motion_blur=True,
            )
            ok = False
            err = ""
            try:
                ok = bool(backend.start())  # type: ignore[attr-defined]
                if not ok:
                    err = (
                        "Make sure your PlayStation 4 Camera is plugged into a USB 3.0 port and not in use by "
                        "another application."
                    )
            except Exception as exc:
                err = f"Camera error: {exc}"

            stale = (
                self._is_closing
                or (gen != self._preview_generation)
                or (self._active_page not in ("preview", "body"))
            )
            if ok and not stale:
                self._backend = backend
            else:
                try:
                    backend.stop()  # type: ignore[attr-defined]
                except Exception:
                    pass
                ok = False

            if not self._is_closing:
                try:
                    self.preview_start_done_signal.emit(gen, ok, err)
                except RuntimeError:
                    pass

        th = threading.Thread(target=_worker, name="LPSCamPreviewStart", daemon=True)
        self._preview_worker = th
        th.start()

    @Slot(int, bool, str)
    def _on_preview_start_done(self, gen: int, ok: bool, err: str) -> None:
        if gen != self._preview_generation:
            return
        self._is_starting_preview = False
        if self._is_closing or self._active_page not in ("preview", "body"):
            self.stop_preview()
            return
        if not ok or self._backend is None:
            self._preview_failed_once = True
            self.preview_page.set_streaming_state(False, status_text="Unavailable", error_text=err)
            if self._active_page == "body":
                self.body_page.set_active_state(False, error_text=err)
            return

        self._fps_frames = 0
        self._fps_t0 = time.monotonic()
        self._fps_display = 0.0
        usb_dev = getattr(self._backend, "usb_dev", None)
        self.preview_page.chk_led.blockSignals(True)
        self.preview_page.chk_led.setChecked(bool(getattr(usb_dev, "led_on", True)))
        self.preview_page.chk_led.blockSignals(False)
        self.preview_page.set_streaming_state(True, status_text="Live")
        self.timer_preview.start(16)

        if self._active_page == "body":
            self._maybe_enable_body_tracking()

    def _maybe_enable_body_tracking(self) -> None:
        if (
            self._is_closing
            or self._active_page != "body"
            or self._backend is None
            or self._body_tracking_active
            or self._is_starting_body
            or self._body_failed_once
        ):
            return
        if not hasattr(self._backend, "enable_body_tracking"):
            self._body_failed_once = True
            self.body_page.set_active_state(
                False,
                error_text="Body Tracking requires LPSCamService (install LPSCam SDK or run LPSCamService.exe).",
            )
            return

        self._is_starting_body = True
        gen = self._preview_generation
        backend = self._backend
        self.body_page.set_starting_state("Initializing ONNX Runtime (DirectML / CPU)...")

        def _worker():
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
                    self.body_start_done_signal.emit(gen, ok, err)
                except RuntimeError:
                    pass

        th = threading.Thread(target=_worker, name="LPSCamBodyEnable", daemon=True)
        self._body_worker = th
        th.start()

    @Slot(int, bool, str)
    def _on_body_start_done(self, gen: int, ok: bool, err: str) -> None:
        self._is_starting_body = False
        if gen != self._preview_generation or self._is_closing or self._active_page != "body":
            if ok and not self._is_closing and self._backend is not None and hasattr(self._backend, "enable_body_tracking"):
                try:
                    self._backend.enable_body_tracking(False)  # type: ignore[attr-defined]
                except Exception:
                    pass
            return
        if not ok:
            self._body_failed_once = True
            self._body_tracking_active = False
            self.body_page.set_active_state(False, error_text=err)
            return
        self._body_tracking_active = True
        self._last_body_frame = None
        self._last_body_mask = None
        self._body_fps_frames = 0
        self._body_fps_t0 = time.monotonic()
        self._body_fps_display = 0.0
        self._body_canvas_dirty = True
        self.body_page.set_active_state(True)
        self._render_body_view()

    def _on_body_display_option_changed(self) -> None:
        if self._active_page == "body" and self._body_tracking_active:
            self._body_canvas_dirty = True
            self._render_body_view()

    def _render_body_view(self) -> None:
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

    def _disable_body_tracking(self, *, closing: bool = False) -> None:
        self._is_starting_body = False
        self._last_body_frame = None
        self._last_body_mask = None
        self._body_canvas_dirty = False
        was_active = self._body_tracking_active
        self._body_tracking_active = False
        backend = self._backend
        if not closing and was_active and backend is not None and hasattr(backend, "enable_body_tracking"):
            try:
                backend.enable_body_tracking(False)  # type: ignore[attr-defined]
            except Exception:
                pass
        if not closing:
            self.body_page.set_active_state(False)

    def stop_preview(self, *, closing: bool = False) -> None:
        self._preview_generation += 1
        self.timer_preview.stop()
        self._is_starting_preview = False
        self._disable_body_tracking(closing=closing)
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

    def _on_preview_led_toggled(self, enabled: bool) -> None:
        backend = self._backend
        usb_dev = getattr(backend, "usb_dev", None) if backend is not None else None
        if usb_dev is None:
            return
        threading.Thread(
            target=lambda: usb_dev.set_led(bool(enabled)),
            name="LPSCamLedToggle",
            daemon=True,
        ).start()

    def _poll_preview_frame(self) -> None:
        backend = self._backend
        if backend is None or self._is_closing:
            return

        # Body Tracking tab: read ONLY body landmarks + 320x240 silhouette mask (zero RGB decoding)
        if self._active_page == "body":
            if not self._body_tracking_active or not hasattr(backend, "read_body_frame"):
                return
            updated = False
            bf = backend.read_body_frame(only_new=True)  # type: ignore[attr-defined]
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
            mk = backend.read_silhouette_mask(only_new=True)  # type: ignore[attr-defined]
            if mk is not None:
                self._last_body_mask = mk
                updated = True
            if updated or self._body_canvas_dirty:
                self._body_canvas_dirty = False
                self._render_body_view()
            return

        frame = backend.read_frame(only_new=True)  # type: ignore[attr-defined]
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

    def closeEvent(self, event) -> None:
        self._is_closing = True
        if self.timer_probe is not None:
            self.timer_probe.stop()
        self.timer_preview.stop()
        try:
            self.stacked_view.stop_animation()
        except Exception:
            pass
        # Cancels any in-flight overlapped pipe I/O in LPSCam.dll (<1ms) before closing
        self.stop_preview(closing=True)
        for th in (self._body_worker, self._preview_worker):
            if th is not None and th.is_alive():
                try:
                    th.join(timeout=0.5)
                except Exception:
                    pass
        event.accept()


__all__ = ["LPSCamSDKWindow"]
