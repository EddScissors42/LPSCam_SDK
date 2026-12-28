"""
Simplified Driver Management Page for LPSCam SDK (Qt 6).
Designed for everyday users: plain-language camera & driver status, 1-click Install/Repair,
clean Uninstall, and automatic background firmware staging (no manual firmware buttons).
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ui.theme import PALETTE
from ui.widgets import CardSectionHeader, SettingRow, StatusPill


class DriverPage(QWidget):
    """Page 0: Friendly PlayStation 4 Camera Driver Manager."""

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        on_refresh: Optional[Callable[[], None]] = None,
        on_install_repair: Optional[Callable[[], None]] = None,
        on_uninstall: Optional[Callable[[], None]] = None,
        on_open_driver_folder: Optional[Callable[[], None]] = None,
        on_open_wizard: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent)
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body

        self._on_refresh = on_refresh
        self._on_install_repair = on_install_repair
        self._on_uninstall = on_uninstall
        self._on_open_driver_folder = on_open_driver_folder
        self._on_open_wizard = on_open_wizard

        self._hw_status: dict = {"state": "DISCONNECTED"}
        self._drv_info: dict = {}
        self._busy_driver = False
        self._pix_ok = QPixmap()
        self._pix_warn = QPixmap()
        self._pix_err = QPixmap()
        self._icon_reload = QIcon()
        self._theme_widgets = []

        self._build_ui()
        self.refresh_theme()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.viewport().setStyleSheet("QWidget#qt_scrollarea_viewport { background: transparent; border: none; }")

        content = QWidget(scroll)
        content.setStyleSheet("background: transparent;")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 2, 8, 10)
        layout.setSpacing(12)

        # Page Header
        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(2, 0, 2, 2)
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        self.lbl_page_title = QLabel("Camera Driver", content)
        self.lbl_page_sub = QLabel(
            "Manage your PlayStation 4 Camera driver for Windows and compatible games.",
            content,
        )
        self.lbl_page_sub.setWordWrap(True)
        hdr_col.addWidget(self.lbl_page_title)
        hdr_col.addWidget(self.lbl_page_sub)
        hdr_row.addLayout(hdr_col, stretch=1)

        self.btn_refresh = QPushButton(" Refresh", content)
        self.btn_refresh.setProperty("class", "btn_secondary")
        self.btn_refresh.setFixedHeight(34)
        self.btn_refresh.setIconSize(QSize(14, 14))
        self.btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_refresh is not None:
            self.btn_refresh.clicked.connect(self._on_refresh)
        hdr_row.addWidget(self.btn_refresh, alignment=Qt.AlignmentFlag.AlignTop)
        layout.addLayout(hdr_row)

        # Live Hardware Status Balloon
        self.status_card = QFrame(content)
        self.status_card.setProperty("class", "status_balloon")
        st_outer = QVBoxLayout(self.status_card)
        st_outer.setContentsMargins(16, 14, 16, 14)
        st_outer.setSpacing(10)

        st_top = QHBoxLayout()
        st_top.setSpacing(14)
        self.lbl_status_icon = QLabel(self.status_card)
        self.lbl_status_icon.setFixedSize(38, 38)
        self.lbl_status_icon.setStyleSheet("background: transparent; border: none;")
        st_top.addWidget(self.lbl_status_icon)

        st_text = QVBoxLayout()
        st_text.setSpacing(2)
        self.lbl_hw_title = QLabel("Checking PlayStation 4 Camera...", self.status_card)
        self.lbl_hw_subtitle = QLabel("Looking for your camera and driver status...", self.status_card)
        self.lbl_hw_subtitle.setWordWrap(True)
        st_text.addWidget(self.lbl_hw_title)
        st_text.addWidget(self.lbl_hw_subtitle)
        st_top.addLayout(st_text, stretch=1)
        st_outer.addLayout(st_top)

        pills_row = QHBoxLayout()
        pills_row.setSpacing(8)
        self.pill_driver = StatusPill("Driver: Checking", "neutral", self.font_heading, self.status_card)
        self.pill_hardware = StatusPill("Camera: Checking", "neutral", self.font_heading, self.status_card)
        self._theme_widgets.extend([self.pill_driver, self.pill_hardware])
        pills_row.addWidget(self.pill_driver)
        pills_row.addWidget(self.pill_hardware)
        pills_row.addStretch()
        st_outer.addLayout(pills_row)
        layout.addWidget(self.status_card)

        # Prominent 1-click Install CTA when driver is not installed
        self.btn_quick_install = QPushButton("Install PlayStation 4 Camera Driver", content)
        self.btn_quick_install.setProperty("class", "btn_balloon_action")
        self.btn_quick_install.setFixedHeight(42)
        self.btn_quick_install.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_install_repair is not None:
            self.btn_quick_install.clicked.connect(self._on_install_repair)
        self.btn_quick_install.setVisible(False)
        layout.addWidget(self.btn_quick_install)

        # Progress bar box during install / repair / uninstall
        self.progress_box = QFrame(content)
        self.progress_box.setObjectName("ps4DriverProgressBox")
        prog_lay = QVBoxLayout(self.progress_box)
        prog_lay.setContentsMargins(14, 10, 14, 10)
        prog_lay.setSpacing(6)

        self.progress_bar = QProgressBar(self.progress_box)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(6)
        prog_lay.addWidget(self.progress_bar)

        prog_meta = QHBoxLayout()
        self.lbl_progress_step = QLabel("Preparing driver installation...", self.progress_box)
        self.lbl_progress_pct = QLabel("0%", self.progress_box)
        self.lbl_progress_pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        prog_meta.addWidget(self.lbl_progress_step, stretch=1)
        prog_meta.addWidget(self.lbl_progress_pct)
        prog_lay.addLayout(prog_meta)
        self.progress_box.setVisible(False)
        layout.addWidget(self.progress_box)

        # Unified Driver Management Card
        self.driver_card = QFrame(content)
        self.driver_card.setProperty("class", "card")
        drv_lay = QVBoxLayout(self.driver_card)
        drv_lay.setContentsMargins(0, 0, 0, 6)
        drv_lay.setSpacing(0)

        hdr_drv = CardSectionHeader(
            "PlayStation 4 Camera Driver",
            "Driver and firmware are configured automatically for Windows and Legacy Lab",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.driver_card,
        )
        self._theme_widgets.append(hdr_drv)
        drv_lay.addWidget(hdr_drv)

        row_drv_status = SettingRow(
            "Installation Status",
            "Checking Windows driver status...",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.driver_card,
        )
        self.lbl_driver_status = row_drv_status.lbl_subtitle
        self.btn_open_driver_folder = QPushButton("Open Folder", row_drv_status)
        self.btn_open_driver_folder.setProperty("class", "btn_secondary")
        self.btn_open_driver_folder.setFixedHeight(32)
        self.btn_open_driver_folder.setEnabled(False)
        self.btn_open_driver_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_open_driver_folder is not None:
            self.btn_open_driver_folder.clicked.connect(self._on_open_driver_folder)
        row_drv_status.control_layout.addWidget(self.btn_open_driver_folder)
        self._theme_widgets.append(row_drv_status)
        drv_lay.addWidget(row_drv_status)

        row_drv_maint = SettingRow(
            "Driver Actions",
            "Reinstall if your camera stops appearing, or remove the driver cleanly.",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.driver_card,
        )
        self.btn_repair_driver = QPushButton("Install", row_drv_maint)
        self.btn_repair_driver.setProperty("class", "btn_secondary")
        self.btn_repair_driver.setFixedHeight(32)
        self.btn_repair_driver.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_install_repair is not None:
            self.btn_repair_driver.clicked.connect(self._on_install_repair)
        row_drv_maint.control_layout.addWidget(self.btn_repair_driver)

        self.btn_uninstall_driver = QPushButton("Uninstall", row_drv_maint)
        self.btn_uninstall_driver.setProperty("class", "btn_secondary")
        self.btn_uninstall_driver.setFixedHeight(32)
        self.btn_uninstall_driver.setEnabled(False)
        self.btn_uninstall_driver.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_uninstall is not None:
            self.btn_uninstall_driver.clicked.connect(self._on_uninstall)
        row_drv_maint.control_layout.addWidget(self.btn_uninstall_driver)
        self._theme_widgets.append(row_drv_maint)
        drv_lay.addWidget(row_drv_maint)

        row_wizard = SettingRow(
            "Guided Setup Wizard",
            "Run the step-by-step Windows installer wizard at any time.",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.driver_card,
        )
        self.btn_open_wizard = QPushButton("Run Setup Wizard", row_wizard)
        self.btn_open_wizard.setProperty("class", "btn_secondary")
        self.btn_open_wizard.setFixedHeight(32)
        self.btn_open_wizard.setCursor(Qt.CursorShape.PointingHandCursor)
        if self._on_open_wizard is not None:
            self.btn_open_wizard.clicked.connect(self._on_open_wizard)
        row_wizard.control_layout.addWidget(self.btn_open_wizard)
        self._theme_widgets.append(row_wizard)
        drv_lay.addWidget(row_wizard)

        layout.addWidget(self.driver_card)
        layout.addStretch()
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)

    def set_icons(self, pix_ok: QPixmap, pix_warn: QPixmap, pix_err: QPixmap, icon_reload: QIcon) -> None:
        self._pix_ok = pix_ok
        self._pix_warn = pix_warn
        self._pix_err = pix_err
        self._icon_reload = icon_reload
        self.btn_refresh.setIcon(icon_reload)
        self._apply_status_visuals()

    def set_busy_driver(self, busy: bool, step_text: str = "") -> None:
        self._busy_driver = bool(busy)
        if busy:
            self.progress_box.setVisible(True)
            if step_text:
                self.set_progress(self.progress_bar.value(), step_text)
        else:
            self.progress_box.setVisible(False)
        self._apply_status_visuals()

    def set_progress(self, pct: int, step_text: str) -> None:
        val = max(0, min(100, int(pct)))
        self.progress_bar.setValue(val)
        self.lbl_progress_step.setText(str(step_text))
        self.lbl_progress_pct.setText(f"{val}%")
        self._style_progress_bar()

    def update_status(self, hw_status: dict, drv_info: dict) -> None:
        self._hw_status = dict(hw_status or {})
        self._drv_info = dict(drv_info or {})
        self._apply_status_visuals()

    def _apply_status_visuals(self) -> None:
        state = str(self._hw_status.get("state") or "DISCONNECTED")
        installed = bool(self._drv_info.get("installed", False))
        is_own = bool(self._drv_info.get("is_own", False))
        fw_present = bool(self._drv_info.get("firmware_present", self._hw_status.get("firmware_cached", False)))
        drv_path = str(self._drv_info.get("driver_path") or "").strip()

        if state == "READY":
            self.lbl_status_icon.setPixmap(self._pix_ok)
            self.lbl_hw_title.setText("PlayStation 4 Camera Ready")
            self.lbl_hw_subtitle.setText(
                "Connected and ready! Switch to Camera Preview on the left to view your camera live."
            )
            self.pill_hardware.set_tone("ok", "Camera: Connected")
        elif state == "BOOTLOADER_UPLOADING":
            self.lbl_status_icon.setPixmap(self._pix_ok if installed else self._pix_warn)
            self.lbl_hw_title.setText("PlayStation 4 Camera Connected")
            self.lbl_hw_subtitle.setText(
                "Driver is ready! Open Camera Preview or launch your game to activate the camera automatically."
            )
            self.pill_hardware.set_tone("ok", "Camera: Connected")
        elif state == "DRIVER_MISSING":
            self.lbl_status_icon.setPixmap(self._pix_warn)
            self.lbl_hw_title.setText("Driver Needed")
            self.lbl_hw_subtitle.setText(
                "Your PlayStation 4 Camera is plugged in, but the Windows driver isn't installed yet."
            )
            self.pill_hardware.set_tone("warn", "Camera: Needs Driver")
        else:
            self.lbl_status_icon.setPixmap(self._pix_err)
            self.lbl_hw_title.setText("PlayStation 4 Camera Not Connected")
            self.lbl_hw_subtitle.setText(
                "Plug your PlayStation 4 Camera into a USB 3.0 port using an AUX-to-USB adapter."
            )
            self.pill_hardware.set_tone("err", "Camera: Disconnected")

        if installed and fw_present:
            self.pill_driver.set_tone("ok", "Driver: Ready")
        elif installed:
            self.pill_driver.set_tone("warn", "Driver: Ready (Firmware Pending)")
        else:
            self.pill_driver.set_tone("err", "Driver: Not Installed")

        self.btn_quick_install.setVisible((state == "DRIVER_MISSING" or not installed) and not self._busy_driver)
        self.btn_quick_install.setEnabled(not self._busy_driver)

        if self.lbl_driver_status is not None:
            if self._busy_driver:
                self.lbl_driver_status.setText("Installing driver (approve the Windows permission prompt if asked)...")
            elif installed and fw_present:
                self.lbl_driver_status.setText("Installed and ready — driver and camera firmware are up to date.")
            elif installed:
                self.lbl_driver_status.setText("Driver installed — firmware will be downloaded automatically on first use.")
            else:
                self.lbl_driver_status.setText("Not installed yet. Click Install to set up your camera.")

        self.btn_open_driver_folder.setEnabled((not self._busy_driver) and bool(drv_path))
        self.btn_repair_driver.setEnabled(not self._busy_driver)
        self.btn_repair_driver.setText(
            "Working..." if self._busy_driver else ("Repair" if installed else "Install")
        )
        self.btn_uninstall_driver.setEnabled((not self._busy_driver) and is_own)
        self.btn_open_wizard.setEnabled(not self._busy_driver)

    def _style_progress_bar(self) -> None:
        pct = self.progress_bar.value()
        bar_color = PALETTE["status_ok"] if pct >= 100 else PALETTE["ps_blue"]
        self.progress_box.setStyleSheet(
            f"QFrame#ps4DriverProgressBox {{ background-color: {PALETTE['bg_card_subtle']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 12px; }}"
        )
        self.progress_bar.setStyleSheet(
            f"QProgressBar {{ background-color: {PALETTE['border_subtle']}; border: none; border-radius: 3px; }}"
            f"QProgressBar::chunk {{ background-color: {bar_color}; border-radius: 3px; }}"
        )
        self.lbl_progress_step.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; color: {PALETTE['text_muted']}; "
            "background: transparent; border: none;"
        )
        self.lbl_progress_pct.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 11px; font-weight: bold; "
            f"color: {bar_color}; background: transparent; border: none;"
        )

    def refresh_theme(self) -> None:
        self.lbl_page_title.setStyleSheet(
            f"font-family: '{self.font_title}'; font-size: 22px; font-weight: 600; "
            f"color: {PALETTE['ps_blue']}; background: transparent; border: none;"
        )
        self.lbl_page_sub.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 12px; "
            f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        self.lbl_hw_title.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 14px; font-weight: bold; "
            f"color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        self.lbl_hw_subtitle.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; "
            f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        self.btn_uninstall_driver.setStyleSheet(
            f"QPushButton {{ font-family: '{self.font_heading}'; font-size: 11px; font-weight: 600; "
            f"background-color: {PALETTE['input_bg']}; color: #DC2626; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 10px; padding: 7px 14px; }}"
            "QPushButton:hover { background-color: rgba(220, 38, 38, 0.12); border-color: rgba(220, 38, 38, 0.45); }"
            f"QPushButton:disabled {{ color: {PALETTE['text_dim']}; border-color: {PALETTE['border_subtle']}; }}"
        )
        self._style_progress_bar()
        for w in self._theme_widgets:
            w.refresh_theme()
        self._apply_status_visuals()


__all__ = ["DriverPage"]
