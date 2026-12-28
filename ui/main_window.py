"""
Main PlayStation-Themed Qt 6 Window for LPSCam SDK.
Features:
- Full-window First-Start Windows-Installer-style Setup Wizard when the WinUSB driver is not installed yet
- Simplified Camera Driver manager (driver + firmware handled automatically)
- Instant auto-starting embedded Camera Preview when switching to the Preview tab
"""
from __future__ import annotations

import json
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
    PS4CameraBackend,
    PS4DriverInstaller,
    PS4FirmwareManager,
    PS4UsbDevice,
    find_ps4_device_paths,
    get_app_data_dir,
    open_in_shell,
)
from ui.icons import (
    generate_driver_icons_pil,
    generate_pscam_icons_pil,
    generate_reload_icon_pil,
    generate_status_icons_pil,
    get_dropdown_arrow_url,
)
from ui.pages import DriverPage, FirstStartWizardPage, PreviewPage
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
    is_dark_mode,
    load_custom_fonts_qt,
)
from ui.widgets import DeviceNavCard, SlidingStackedWidget, ToggleSwitch, pil_to_qpixmap
from version import VERSION_STRING, WINDOW_TITLE


class LPSCamSDKWindow(QMainWindow):
    """Primary window for LPSCam SDK (First-Start Installer + Driver Manager + Auto-Start Preview)."""

    status_ready_signal = Signal(dict, dict)
    driver_progress_signal = Signal(str, int, str)
    driver_action_done_signal = Signal(str, bool, str)
    preview_start_done_signal = Signal(int, bool, str)

    def __init__(
        self,
        parent=None,
        *,
        auto_poll: bool = True,
        force_setup: bool = False,
        backend_factory: Callable[..., PS4CameraBackend] = PS4CameraBackend,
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
        self._prefs = self._load_prefs()
        self._is_closing = False
        self._is_probing = False
        self._is_starting_preview = False
        self._wizard_open = False
        self._preview_generation = 0
        self._preview_failed_once = False
        self._active_page = "driver"
        self._hw_status: dict = {"state": "DISCONNECTED"}
        self._drv_info: dict = {}
        self._backend: Optional[PS4CameraBackend] = None
        self._fps_frames = 0
        self._fps_t0 = time.monotonic()
        self._fps_display = 0.0

        apply_theme_palette(bool(self._prefs.get("dark_mode", False)))
        self._load_pixmaps()
        self._setup_palette()
        self._setup_style()
        self._build_ui()
        try:
            apply_windows_titlebar_theme(int(self.winId()), is_dark_mode())
        except Exception:
            pass

        self.timer_preview = QTimer(self)
        self.timer_preview.timeout.connect(self._poll_preview_frame)

        self._connect_signals()
        self.switch_page("driver", animate=False)

        # Decide whether to open directly in First-Start Setup Wizard
        should_show_wizard = bool(force_setup)
        if not should_show_wizard and auto_poll:
            try:
                has_drv = PS4DriverInstaller.has_driver_store_package_fast(use_cache=False) or bool(
                    find_ps4_device_paths()
                )
                should_show_wizard = not has_drv
            except Exception:
                should_show_wizard = False

        if should_show_wizard:
            self.open_setup_wizard(animate=False)
        else:
            self._wizard_open = False
            self.root_stack.setCurrentIndex(0)

        if auto_poll:
            self._probe_status_async(use_cache=False)
            self.timer_probe = QTimer(self)
            self.timer_probe.timeout.connect(lambda: self._probe_status_async(use_cache=True))
            self.timer_probe.start(1200)
        else:
            self.timer_probe = None

    # =========================================================================
    # PREFERENCES
    # =========================================================================
    @staticmethod
    def _prefs_path() -> Path:
        return get_app_data_dir() / "ui_prefs.json"

    def _load_prefs(self) -> dict:
        try:
            p = self._prefs_path()
            if p.is_file():
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return {"dark_mode": False}

    def _save_prefs(self) -> None:
        try:
            p = self._prefs_path()
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._prefs, indent=2), encoding="utf-8")
            tmp.replace(p)
        except Exception:
            pass

    # =========================================================================
    # ASSETS & STYLING
    # =========================================================================
    def _load_pixmaps(self) -> None:
        dark = is_dark_mode()
        p_drv_a, p_drv_i = generate_driver_icons_pil(target_box=(38, 26), scale=4, dark_mode=dark)
        p_cam_a, p_cam_i = generate_pscam_icons_pil(target_box=(38, 26), scale=4, dark_mode=dark)
        p_hero_a, _ = generate_pscam_icons_pil(target_box=(64, 44), scale=4, dark_mode=dark)
        p_err, p_ok, p_warn = generate_status_icons_pil(size=(38, 38), scale=4, dark_mode=dark)
        p_rel_a, p_rel_d = generate_reload_icon_pil(size=(15, 15), scale=4, dark_mode=dark)

        self.pix_driver_act = pil_to_qpixmap(p_drv_a, dpr=4.0)
        self.pix_driver_inact = pil_to_qpixmap(p_drv_i, dpr=4.0)
        self.pix_cam_act = pil_to_qpixmap(p_cam_a, dpr=4.0)
        self.pix_cam_inact = pil_to_qpixmap(p_cam_i, dpr=4.0)
        self.pix_cam_hero = pil_to_qpixmap(p_hero_a, dpr=4.0)
        self.pix_status_err = pil_to_qpixmap(p_err, dpr=4.0)
        self.pix_status_ok = pil_to_qpixmap(p_ok, dpr=4.0)
        self.pix_status_warn = pil_to_qpixmap(p_warn, dpr=4.0)

        self.icon_reload = QIcon()
        self.icon_reload.addPixmap(pil_to_qpixmap(p_rel_a, dpr=4.0), QIcon.Mode.Normal, QIcon.State.Off)
        self.icon_reload.addPixmap(pil_to_qpixmap(p_rel_d, dpr=4.0), QIcon.Mode.Disabled, QIcon.State.Off)

    def _setup_palette(self) -> None:
        pal = build_app_palette(dark_mode=is_dark_mode())
        self.setPalette(pal)
        app = QApplication.instance()
        if app is not None:
            app.setPalette(pal)

    def _setup_style(self) -> None:
        dark = is_dark_mode()
        arrow_url = get_dropdown_arrow_url(ICON_ARROW_DOWN_PATH, dark_mode=dark)
        self.setStyleSheet(build_main_stylesheet(self.font_body, self.font_heading, arrow_url, dark_mode=dark))

    def _refresh_combobox_views(self) -> None:
        popup_css = (
            f"background-color: {PALETTE['bg_popup']}; color: {PALETTE['text_main']}; "
            f"selection-background-color: {PALETTE['ps_blue']}; selection-color: #FFFFFF;"
        )
        for cb in self.findChildren(QComboBox):
            cb.view().setStyleSheet(popup_css)

    # =========================================================================
    # UI LAYOUT (ROOT STACK: 0 = MAIN APP SHELL, 1 = FIRST-START INSTALLER WIZARD)
    # =========================================================================
    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)

        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.root_stack = SlidingStackedWidget(central)
        outer.addWidget(self.root_stack)

        # Root View 0: Main Application Shell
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
        self.driver_page = DriverPage(
            self.stacked_view,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            on_refresh=lambda: self._probe_status_async(use_cache=False),
            on_install_repair=self._on_install_repair_driver,
            on_uninstall=self._on_uninstall_driver,
            on_open_driver_folder=self._on_open_driver_folder,
            on_open_wizard=lambda: self.open_setup_wizard(animate=True),
        )
        self.driver_page.set_icons(self.pix_status_ok, self.pix_status_warn, self.pix_status_err, self.icon_reload)

        self.preview_page = PreviewPage(
            self.stacked_view,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            on_retry_preview=self._on_retry_preview,
            on_preset_changed=self._on_preview_preset_changed,
            on_eye_changed=self._on_preview_eye_changed,
            on_led_toggled=self._on_preview_led_toggled,
            on_open_driver_page=lambda: self.open_setup_wizard(animate=True),
        )

        self.stacked_view.addWidget(self.driver_page)
        self.stacked_view.addWidget(self.preview_page)
        content_lay.addWidget(self.stacked_view, stretch=1)
        shell_lay.addWidget(content, stretch=1)
        self.root_stack.addWidget(self.main_shell)

        # Root View 1: Full-Window First-Start Windows Installer Wizard
        self.setup_wizard = FirstStartWizardPage(
            self.root_stack,
            font_title=self.font_title,
            font_heading=self.font_heading,
            font_body=self.font_body,
            on_start_install=self._on_wizard_start_install,
            on_skip=lambda: self.close_setup_wizard(target_page="driver"),
            on_open_preview=lambda: self.close_setup_wizard(target_page="preview"),
            on_open_driver=lambda: self.close_setup_wizard(target_page="driver"),
        )
        self.setup_wizard.set_icons(
            self.pix_cam_hero, self.pix_status_ok, self.pix_status_warn, self.pix_status_err
        )
        self.root_stack.addWidget(self.setup_wizard)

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

        self.lbl_brand_sub = QLabel("PLAYSTATION 4 CAMERA", self.sidebar_frame)
        lay.addWidget(self.lbl_brand_sub)
        lay.addSpacing(12)

        self.sidebar_div = QFrame(self.sidebar_frame)
        self.sidebar_div.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(self.sidebar_div)
        lay.addSpacing(14)

        self.lbl_nav_hdr = QLabel("MENU", self.sidebar_frame)
        lay.addWidget(self.lbl_nav_hdr)
        lay.addSpacing(8)

        self.card_driver = DeviceNavCard(
            "Camera Driver", "Install, Repair & Status", self.font_heading, self.font_body, self.sidebar_frame
        )
        self.card_driver.set_icons(self.pix_driver_act, self.pix_driver_inact)
        self.card_driver.clicked.connect(lambda: self.switch_page("driver"))
        lay.addWidget(self.card_driver)
        lay.addSpacing(7)

        self.card_preview = DeviceNavCard(
            "Camera Preview", "Instant Live Video", self.font_heading, self.font_body, self.sidebar_frame
        )
        self.card_preview.set_icons(self.pix_cam_act, self.pix_cam_inact)
        self.card_preview.clicked.connect(lambda: self.switch_page("preview"))
        lay.addWidget(self.card_preview)

        lay.addStretch()

        self.sidebar_footer_div = QFrame(self.sidebar_frame)
        self.sidebar_footer_div.setFrameShape(QFrame.Shape.HLine)
        lay.addWidget(self.sidebar_footer_div)
        lay.addSpacing(12)

        dark_row = QHBoxLayout()
        dark_row.setContentsMargins(4, 0, 4, 0)
        self.lbl_dark_mode = QLabel("Dark Mode", self.sidebar_frame)
        self.chk_dark_mode = ToggleSwitch("", self.sidebar_frame)
        self.chk_dark_mode.setChecked(is_dark_mode())
        self.chk_dark_mode.toggled.connect(self._on_dark_mode_toggled)
        dark_row.addWidget(self.lbl_dark_mode)
        dark_row.addStretch()
        dark_row.addWidget(self.chk_dark_mode)
        lay.addLayout(dark_row)
        lay.addSpacing(10)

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
            f"font-family: '{self.font_heading}'; font-size: 9.5px; font-weight: 600; letter-spacing: 1.0px; "
            f"color: {PALETTE['text_dim']}; background: transparent;"
        )
        div_css = f"background-color: {PALETTE['border_subtle']}; max-height: 1px; border: none;"
        self.sidebar_div.setStyleSheet(div_css)
        self.sidebar_footer_div.setStyleSheet(div_css)
        self.lbl_nav_hdr.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 10px; font-weight: 600; letter-spacing: 0.8px; "
            f"color: {PALETTE['text_dim']}; background: transparent; padding-left: 6px;"
        )
        self.lbl_dark_mode.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 11.5px; font-weight: 600; "
            f"color: {PALETTE['text_main']}; background: transparent;"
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

    # =========================================================================
    # NAVIGATION & WIZARD TRANSITIONS
    # =========================================================================
    def open_setup_wizard(self, animate: bool = True) -> None:
        """Opens the full-window First-Start Setup Wizard and releases any live camera stream."""
        self._wizard_open = True
        self.stop_preview()
        self.setup_wizard.show_welcome()
        self.setup_wizard.set_hardware_connected(
            bool(self._hw_status.get("connected", False)),
            str(self._hw_status.get("state") or ""),
        )
        if animate:
            self.root_stack.slide_to_index(1)
        else:
            self.root_stack.setCurrentIndex(1)

    def close_setup_wizard(self, target_page: str = "driver", animate: bool = True) -> None:
        """Returns from the Setup Wizard to the main shell on `target_page` ('driver' or 'preview')."""
        self._wizard_open = False
        if animate:
            self.root_stack.slide_to_index(0)
        else:
            self.root_stack.setCurrentIndex(0)
        self.switch_page(target_page, animate=False)

    def is_wizard_open(self) -> bool:
        return bool(self._wizard_open)

    def switch_page(self, page_id: str, animate: bool = True) -> None:
        idx = 1 if page_id == "preview" else 0
        self._active_page = "preview" if idx == 1 else "driver"
        self.card_driver.set_active(idx == 0)
        self.card_preview.set_active(idx == 1)
        if animate:
            self.stacked_view.slide_to_index(idx)
        else:
            self.stacked_view.setCurrentIndex(idx)

        if self._active_page == "preview":
            self._preview_failed_once = False
            self._maybe_auto_start_preview()
        else:
            self.stop_preview()

    def _on_dark_mode_toggled(self, enabled: bool) -> None:
        self._prefs["dark_mode"] = bool(enabled)
        self._save_prefs()
        self.apply_theme(bool(enabled))

    def apply_theme(self, dark_mode: bool) -> None:
        apply_theme_palette(bool(dark_mode))
        self._load_pixmaps()
        self._setup_palette()
        self._setup_style()
        try:
            apply_windows_titlebar_theme(int(self.winId()), bool(dark_mode))
        except Exception:
            pass

        self._style_sidebar()
        self.card_driver.set_icons(self.pix_driver_act, self.pix_driver_inact)
        self.card_driver.refresh_theme()
        self.card_preview.set_icons(self.pix_cam_act, self.pix_cam_inact)
        self.card_preview.refresh_theme()
        self.chk_dark_mode.refresh_theme()
        self.driver_page.set_icons(self.pix_status_ok, self.pix_status_warn, self.pix_status_err, self.icon_reload)
        self.driver_page.refresh_theme()
        self.preview_page.refresh_theme()
        self.setup_wizard.set_icons(
            self.pix_cam_hero, self.pix_status_ok, self.pix_status_warn, self.pix_status_err
        )
        self.setup_wizard.refresh_theme()
        self._refresh_combobox_views()
        self.update()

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
        self.setup_wizard.set_hardware_connected(bool(self._hw_status.get("connected", False)), state)

        if state == "DISCONNECTED":
            self._preview_failed_once = False
            if self._backend is not None or self._is_starting_preview:
                self.stop_preview()
        elif self._active_page == "preview" and not self.is_wizard_open():
            self._maybe_auto_start_preview()

    # =========================================================================
    # DRIVER INSTALLATION (AUTOMATICALLY STAGES FIRMWARE TOO — ZERO MANUAL STEPS)
    # =========================================================================
    def _on_wizard_start_install(self) -> None:
        self.stop_preview()
        self.setup_wizard.show_installing()
        self._run_driver_install_worker(source="wizard", force_reinstall=bool(self._drv_info.get("installed", False)))

    def _on_install_repair_driver(self) -> None:
        self.stop_preview()
        force = bool(self._drv_info.get("installed", False))
        self.driver_page.set_busy_driver(True, "Requesting Administrator permission (UAC)...")
        self.driver_page.set_progress(5, "Requesting Administrator permission (UAC)...")
        self._run_driver_install_worker(source="driver", force_reinstall=force)

    def _run_driver_install_worker(self, *, source: str, force_reinstall: bool) -> None:
        def _emit_prog(pct: int, step: str) -> None:
            if not self._is_closing:
                try:
                    self.driver_progress_signal.emit(source, int(pct), str(step))
                except RuntimeError:
                    pass

        def _worker():
            try:
                # 1. Install / repair WinUSB INF package (0 -> 70%)
                res = PS4DriverInstaller.install_or_repair_driver_detailed(
                    force_reinstall=force_reinstall,
                    progress_callback=lambda p, s: _emit_prog(min(70, int(p * 0.70)), s),
                )
                ok = bool(res.get("ok", False))
                msg = str(res.get("message") or "")
                if not ok:
                    if not self._is_closing:
                        self.driver_action_done_signal.emit(source, False, msg or "Driver installation failed.")
                    return

                # 2. Automatically ensure verified OV580 firmware is cached (72 -> 88%)
                _emit_prog(75, "Preparing camera firmware...")
                fw = PS4FirmwareManager.ensure_firmware(allow_download=True)
                fw_note = ""
                if fw is None:
                    fw_note = (
                        "\n\nNote: The WinUSB driver is installed, but camera firmware could not be downloaded "
                        "(offline?). Connect to the internet once when opening Camera Preview."
                    )
                else:
                    # 3. If camera is plugged in bootloader 0580, initialize it right away (90 -> 100%)
                    _emit_prog(90, "Checking connected PlayStation 4 Camera...")
                    hw = PS4UsbDevice.probe_hardware_status()
                    if hw.get("state") == "BOOTLOADER_UPLOADING":
                        _emit_prog(94, "Initializing PlayStation 4 Camera...")
                        PS4FirmwareManager.upload_to_bootloader_device(allow_download=False, wait_reenumerate_s=5.0)

                _emit_prog(100, "Installation complete!")
                final_msg = (
                    "PlayStation 4 Camera WinUSB driver and firmware are installed and ready." + fw_note
                )
                if not self._is_closing:
                    self.driver_action_done_signal.emit(source, True, final_msg)
            except Exception as exc:
                if not self._is_closing:
                    try:
                        self.driver_action_done_signal.emit(source, False, f"Driver setup error: {exc}")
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

    @Slot(str, int, str)
    def _on_driver_progress(self, source: str, pct: int, step: str) -> None:
        if self._is_closing:
            return
        if source == "wizard":
            self.setup_wizard.set_install_progress(pct, step)
        else:
            self.driver_page.set_progress(pct, step)

    @Slot(str, bool, str)
    def _on_driver_action_done(self, source: str, ok: bool, msg: str) -> None:
        if self._is_closing:
            return
        PS4DriverInstaller.invalidate_cache()
        self._probe_status_async(use_cache=False)

        if source == "wizard":
            self.setup_wizard.show_finish(ok, msg)
            return

        self.driver_page.set_busy_driver(False)
        title = "PlayStation 4 Camera Driver" if source == "driver" else "Uninstall Driver"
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
    # INSTANT AUTO-STARTING EMBEDDED CAMERA PREVIEW
    # =========================================================================
    def _maybe_auto_start_preview(self) -> None:
        if self._is_closing or self.is_wizard_open() or self._active_page != "preview":
            return
        if self._backend is not None or self._is_starting_preview or self._preview_failed_once:
            return
        state = str(self._hw_status.get("state") or "DISCONNECTED")
        if state in ("READY", "BOOTLOADER_UPLOADING"):
            self.start_preview()

    def _on_retry_preview(self) -> None:
        self._preview_failed_once = False
        self.start_preview()

    def start_preview(self) -> None:
        if self._is_closing or self._is_starting_preview or self._backend is not None:
            return
        self._is_starting_preview = True
        self._preview_generation += 1
        gen = self._preview_generation

        w, h, fps = self.preview_page.current_preset()
        eye = self.preview_page.current_eye()
        self.preview_page.set_starting_state(f"Starting PlayStation 4 Camera ({w}×{h} @ {fps} FPS)...")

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
                ok = bool(backend.start())
                if not ok:
                    err = (
                        "Make sure your PlayStation 4 Camera is plugged into a USB 3.0 port and not in use by "
                        "another app (such as Legacy Lab)."
                    )
            except Exception as exc:
                err = f"Camera error: {exc}"

            stale = self._is_closing or (gen != self._preview_generation) or (self._active_page != "preview")
            if ok and not stale:
                self._backend = backend
            else:
                try:
                    backend.stop()
                except Exception:
                    pass
                ok = False

            if not self._is_closing:
                try:
                    self.preview_start_done_signal.emit(gen, ok, err)
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="LPSCamPreviewStart", daemon=True).start()

    @Slot(int, bool, str)
    def _on_preview_start_done(self, gen: int, ok: bool, err: str) -> None:
        if gen != self._preview_generation:
            return
        self._is_starting_preview = False
        if self._is_closing or self._active_page != "preview" or self.is_wizard_open():
            self.stop_preview()
            return
        if not ok or self._backend is None:
            self._preview_failed_once = True
            self.preview_page.set_streaming_state(False, status_text="Unavailable", error_text=err)
            return

        self._fps_frames = 0
        self._fps_t0 = time.monotonic()
        self._fps_display = 0.0
        self.preview_page.chk_led.blockSignals(True)
        self.preview_page.chk_led.setChecked(bool(getattr(self._backend.usb_dev, "led_on", True)))
        self.preview_page.chk_led.blockSignals(False)
        self.preview_page.set_streaming_state(True, status_text="Live")
        self.timer_preview.start(16)

    def stop_preview(self) -> None:
        self._preview_generation += 1
        self.timer_preview.stop()
        self._is_starting_preview = False
        backend = self._backend
        self._backend = None
        if backend is not None:
            try:
                backend.stop()
            except Exception:
                pass
        self.preview_page.set_streaming_state(False, status_text="Waiting")

    def _on_preview_preset_changed(self, _w: int, _h: int, _fps: int) -> None:
        if self._active_page == "preview" and (self._backend is not None or self._is_starting_preview):
            self.stop_preview()
            self._preview_failed_once = False
            self.start_preview()

    def _on_preview_eye_changed(self, eye: str) -> None:
        if self._backend is not None:
            try:
                self._backend.set_eye(eye)
            except Exception:
                pass

    def _on_preview_led_toggled(self, enabled: bool) -> None:
        backend = self._backend
        if backend is None:
            return
        threading.Thread(
            target=lambda: backend.usb_dev.set_led(bool(enabled)),
            name="LPSCamLedToggle",
            daemon=True,
        ).start()

    def _poll_preview_frame(self) -> None:
        backend = self._backend
        if backend is None or self._is_closing:
            return
        frame = backend.read_frame(only_new=True)
        if frame is None:
            return
        self._fps_frames += 1
        now = time.monotonic()
        dt = now - self._fps_t0
        if dt >= 0.5:
            self._fps_display = self._fps_frames / dt
            self._fps_frames = 0
            self._fps_t0 = now
            self.preview_page.pill_stream.set_tone(
                "ok",
                f"{self._fps_display:.1f} FPS · {backend.actual_width}×{backend.actual_height}",
            )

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
        self.stop_preview()
        event.accept()


__all__ = ["LPSCamSDKWindow"]
