"""
First-Start Windows Installer-Style Setup Wizard for LPSCam SDK (Qt 6).
Automatically shown on first launch when the PlayStation 4 Camera WinUSB driver
is not installed yet (and launchable anytime via `--setup` or the Driver page).

3-step guided flow:
  Step 0 — Welcome: friendly plain-language overview + camera connection hint
  Step 1 — Installing: live progress bar + checklist (WinUSB driver -> Firmware -> Camera ready)
  Step 2 — Done / Error: clear completion summary with direct jump to Camera Preview
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ui.theme import PALETTE, is_dark_mode


class FirstStartWizardPage(QWidget):
    """Full-window Windows-installer-style setup wizard for PlayStation 4 Camera WinUSB driver."""

    STEP_WELCOME = 0
    STEP_INSTALLING = 1
    STEP_FINISH = 2

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        on_start_install: Optional[Callable[[], None]] = None,
        on_skip: Optional[Callable[[], None]] = None,
        on_open_preview: Optional[Callable[[], None]] = None,
        on_open_driver: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent)
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body

        self._on_start_install = on_start_install
        self._on_skip = on_skip
        self._on_open_preview = on_open_preview
        self._on_open_driver = on_open_driver

        self._current_step = self.STEP_WELCOME
        self._finish_ok = True
        self._hw_connected = False
        self._pix_cam_hero = QPixmap()
        self._pix_ok = QPixmap()
        self._pix_warn = QPixmap()
        self._pix_err = QPixmap()

        self.setObjectName("firstStartWizardPage")
        self._build_ui()
        self.refresh_theme()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Left Installer Banner Panel (PlayStation Blue Windows-setup sidebar)
        self.banner_panel = QFrame(self)
        self.banner_panel.setObjectName("wizardBanner")
        self.banner_panel.setFixedWidth(285)
        banner_lay = QVBoxLayout(self.banner_panel)
        banner_lay.setContentsMargins(26, 32, 26, 26)
        banner_lay.setSpacing(0)

        self.lbl_hero_icon = QLabel(self.banner_panel)
        self.lbl_hero_icon.setFixedSize(64, 44)
        self.lbl_hero_icon.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_hero_icon.setStyleSheet("background: transparent; border: none;")
        banner_lay.addWidget(self.lbl_hero_icon)
        banner_lay.addSpacing(14)

        self.lbl_banner_title = QLabel("LPSCam SDK", self.banner_panel)
        banner_lay.addWidget(self.lbl_banner_title)
        banner_lay.addSpacing(4)

        self.lbl_banner_sub = QLabel("PlayStation 4 Camera Setup", self.banner_panel)
        self.lbl_banner_sub.setWordWrap(True)
        banner_lay.addWidget(self.lbl_banner_sub)
        banner_lay.addSpacing(30)

        # Vertical 3-step indicator
        self._step_badges: list[tuple[QLabel, QLabel]] = []
        step_specs = (
            ("1", "Welcome"),
            ("2", "Install Driver"),
            ("3", "Ready to Use"),
        )
        for num, label in step_specs:
            row = QHBoxLayout()
            row.setSpacing(12)
            dot = QLabel(num, self.banner_panel)
            dot.setFixedSize(26, 26)
            dot.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl = QLabel(label, self.banner_panel)
            row.addWidget(dot)
            row.addWidget(lbl, stretch=1)
            banner_lay.addLayout(row)
            banner_lay.addSpacing(14)
            self._step_badges.append((dot, lbl))

        banner_lay.addStretch()

        self.lbl_banner_foot = QLabel(
            "Uses Windows' built-in WinUSB driver.\nNo system security changes required.",
            self.banner_panel,
        )
        self.lbl_banner_foot.setWordWrap(True)
        banner_lay.addWidget(self.lbl_banner_foot)
        root.addWidget(self.banner_panel)

        # Right Installer Content + Classic Bottom Action Footer
        right_panel = QWidget(self)
        right_panel.setObjectName("wizardContentPanel")
        right_lay = QVBoxLayout(right_panel)
        right_lay.setContentsMargins(36, 32, 36, 24)
        right_lay.setSpacing(0)

        self.step_stack = QStackedWidget(right_panel)
        self.step_stack.addWidget(self._build_welcome_step())
        self.step_stack.addWidget(self._build_installing_step())
        self.step_stack.addWidget(self._build_finish_step())
        right_lay.addWidget(self.step_stack, stretch=1)

        self.footer_sep = QFrame(right_panel)
        self.footer_sep.setFrameShape(QFrame.Shape.HLine)
        right_lay.addWidget(self.footer_sep)
        right_lay.addSpacing(16)

        footer = QHBoxLayout()
        footer.setSpacing(10)

        self.btn_secondary = QPushButton("Skip for now", right_panel)
        self.btn_secondary.setProperty("class", "btn_secondary")
        self.btn_secondary.setFixedHeight(40)
        self.btn_secondary.setMinimumWidth(128)
        self.btn_secondary.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_secondary.clicked.connect(self._handle_secondary_clicked)
        footer.addWidget(self.btn_secondary)

        footer.addStretch()

        self.btn_primary = QPushButton("Install Driver", right_panel)
        self.btn_primary.setProperty("class", "btn_cta")
        self.btn_primary.setFixedHeight(40)
        self.btn_primary.setMinimumWidth(175)
        self.btn_primary.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_primary.clicked.connect(self._handle_primary_clicked)
        footer.addWidget(self.btn_primary)

        right_lay.addLayout(footer)
        root.addWidget(right_panel, stretch=1)

    def _build_welcome_step(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 0, 12)
        lay.setSpacing(14)

        self.lbl_welcome_title = QLabel("Set up your PlayStation 4 Camera", page)
        self.lbl_welcome_title.setWordWrap(True)
        lay.addWidget(self.lbl_welcome_title)

        self.lbl_welcome_desc = QLabel(
            "This quick wizard installs everything Windows needs so your PlayStation 4 Camera "
            "works right away in Camera Preview and compatible games like Legacy Lab.",
            page,
        )
        self.lbl_welcome_desc.setWordWrap(True)
        lay.addWidget(self.lbl_welcome_desc)
        lay.addSpacing(4)

        # Feature / what-will-happen summary card
        self.welcome_card = QFrame(page)
        self.welcome_card.setProperty("class", "card")
        c_lay = QVBoxLayout(self.welcome_card)
        c_lay.setContentsMargins(18, 16, 18, 16)
        c_lay.setSpacing(10)

        self.lbl_what_hdr = QLabel("What this installer will do:", self.welcome_card)
        c_lay.addWidget(self.lbl_what_hdr)

        self._welcome_bullets: list[QLabel] = []
        for text in (
            "1.  Install Microsoft's native WinUSB driver for the PlayStation 4 Camera.",
            "2.  Automatically download and verify the camera firmware in the background.",
            "3.  Prepare your camera so you can preview it immediately with no extra steps.",
        ):
            lbl = QLabel(text, self.welcome_card)
            lbl.setWordWrap(True)
            c_lay.addWidget(lbl)
            self._welcome_bullets.append(lbl)
        lay.addWidget(self.welcome_card)

        # Live camera plug-in hint box
        self.hw_hint_box = QFrame(page)
        self.hw_hint_box.setObjectName("wizardHwHint")
        h_lay = QHBoxLayout(self.hw_hint_box)
        h_lay.setContentsMargins(14, 12, 14, 12)
        h_lay.setSpacing(12)

        self.lbl_hint_icon = QLabel(self.hw_hint_box)
        self.lbl_hint_icon.setFixedSize(28, 28)
        self.lbl_hint_icon.setScaledContents(True)
        h_lay.addWidget(self.lbl_hint_icon)

        self.lbl_hint_text = QLabel(
            "Tip: Plug your PlayStation 4 Camera into a USB 3.0 port now (or after setup).",
            self.hw_hint_box,
        )
        self.lbl_hint_text.setWordWrap(True)
        h_lay.addWidget(self.lbl_hint_text, stretch=1)
        lay.addWidget(self.hw_hint_box)

        self.lbl_uac_note = QLabel(
            "Windows will ask for Administrator permission (UAC) when you click Install Driver.",
            page,
        )
        self.lbl_uac_note.setWordWrap(True)
        lay.addWidget(self.lbl_uac_note)
        lay.addStretch()
        return page

    def _build_installing_step(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 0, 12)
        lay.setSpacing(14)

        self.lbl_inst_title = QLabel("Installing Driver...", page)
        lay.addWidget(self.lbl_inst_title)

        self.lbl_inst_desc = QLabel(
            "Please wait while Windows configures the PlayStation 4 Camera driver and prepares the camera firmware. "
            "Approve the Administrator prompt if Windows asks.",
            page,
        )
        self.lbl_inst_desc.setWordWrap(True)
        lay.addWidget(self.lbl_inst_desc)
        lay.addSpacing(8)

        self.inst_card = QFrame(page)
        self.inst_card.setProperty("class", "card")
        c_lay = QVBoxLayout(self.inst_card)
        c_lay.setContentsMargins(20, 18, 20, 18)
        c_lay.setSpacing(12)

        top_row = QHBoxLayout()
        self.lbl_inst_step = QLabel("Starting installation...", self.inst_card)
        self.lbl_inst_pct = QLabel("0%", self.inst_card)
        self.lbl_inst_pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top_row.addWidget(self.lbl_inst_step, stretch=1)
        top_row.addWidget(self.lbl_inst_pct)
        c_lay.addLayout(top_row)

        self.progress_bar = QProgressBar(self.inst_card)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(8)
        c_lay.addWidget(self.progress_bar)

        c_lay.addSpacing(4)
        self.lbl_task_driver = QLabel("•  Installing Windows WinUSB driver package", self.inst_card)
        self.lbl_task_firmware = QLabel("•  Preparing camera firmware", self.inst_card)
        self.lbl_task_camera = QLabel("•  Checking connected PlayStation 4 Camera", self.inst_card)
        c_lay.addWidget(self.lbl_task_driver)
        c_lay.addWidget(self.lbl_task_firmware)
        c_lay.addWidget(self.lbl_task_camera)

        lay.addWidget(self.inst_card)
        lay.addStretch()
        return page

    def _build_finish_step(self) -> QWidget:
        page = QWidget(self)
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 12, 0, 12)
        lay.setSpacing(14)

        icon_row = QHBoxLayout()
        self.lbl_finish_icon = QLabel(page)
        self.lbl_finish_icon.setFixedSize(44, 44)
        self.lbl_finish_icon.setScaledContents(True)
        icon_row.addWidget(self.lbl_finish_icon)
        icon_row.addSpacing(14)

        t_col = QVBoxLayout()
        t_col.setSpacing(2)
        self.lbl_finish_title = QLabel("Setup Complete!", page)
        self.lbl_finish_sub = QLabel(
            "Your PlayStation 4 Camera driver is installed and ready to use.",
            page,
        )
        self.lbl_finish_sub.setWordWrap(True)
        t_col.addWidget(self.lbl_finish_title)
        t_col.addWidget(self.lbl_finish_sub)
        icon_row.addLayout(t_col, stretch=1)
        lay.addLayout(icon_row)
        lay.addSpacing(6)

        self.finish_card = QFrame(page)
        self.finish_card.setProperty("class", "card")
        f_lay = QVBoxLayout(self.finish_card)
        f_lay.setContentsMargins(18, 16, 18, 16)
        f_lay.setSpacing(8)
        self.lbl_finish_detail = QLabel("", self.finish_card)
        self.lbl_finish_detail.setWordWrap(True)
        f_lay.addWidget(self.lbl_finish_detail)
        lay.addWidget(self.finish_card)
        lay.addStretch()
        return page

    # =========================================================================
    # PUBLIC CONTROL API
    # =========================================================================
    def set_icons(self, pix_cam_white: QPixmap, pix_ok: QPixmap, pix_warn: QPixmap, pix_err: QPixmap) -> None:
        self._pix_cam_hero = pix_cam_white
        self._pix_ok = pix_ok
        self._pix_warn = pix_warn
        self._pix_err = pix_err
        if not pix_cam_white.isNull():
            self.lbl_hero_icon.setPixmap(pix_cam_white)
        self._refresh_hint_visuals()
        self._refresh_finish_icon()

    def set_hardware_connected(self, connected: bool, state: str = "") -> None:
        self._hw_connected = bool(connected)
        self._refresh_hint_visuals(state)

    def _refresh_hint_visuals(self, state: str = "") -> None:
        if self._hw_connected:
            self.lbl_hint_icon.setPixmap(self._pix_ok)
            self.lbl_hint_text.setText("PlayStation 4 Camera detected on USB! Ready to install.")
        else:
            self.lbl_hint_icon.setPixmap(self._pix_warn)
            self.lbl_hint_text.setText(
                "Tip: Plug your PlayStation 4 Camera into a USB 3.0 port now (or right after installation)."
            )

    def _refresh_finish_icon(self) -> None:
        self.lbl_finish_icon.setPixmap(self._pix_ok if self._finish_ok else self._pix_err)

    def show_welcome(self) -> None:
        self._current_step = self.STEP_WELCOME
        self.step_stack.setCurrentIndex(self.STEP_WELCOME)
        self.btn_secondary.setText("Skip for now")
        self.btn_secondary.setVisible(True)
        self.btn_secondary.setEnabled(True)
        self.btn_primary.setText("Install Driver")
        self.btn_primary.setVisible(True)
        self.btn_primary.setEnabled(True)
        self._refresh_step_badges()

    def show_installing(self) -> None:
        self._current_step = self.STEP_INSTALLING
        self.step_stack.setCurrentIndex(self.STEP_INSTALLING)
        self.btn_secondary.setVisible(False)
        self.btn_primary.setText("Installing...")
        self.btn_primary.setEnabled(False)
        self.set_install_progress(5, "Requesting Administrator permission (UAC)...")
        self._refresh_step_badges()

    def set_install_progress(self, pct: int, step_text: str) -> None:
        val = max(0, min(100, int(pct)))
        self.progress_bar.setValue(val)
        self.lbl_inst_step.setText(str(step_text))
        self.lbl_inst_pct.setText(f"{val}%")

        if val < 72:
            self.lbl_task_driver.setText("▸  Installing Windows WinUSB driver package...")
            self.lbl_task_firmware.setText("•  Preparing camera firmware")
            self.lbl_task_camera.setText("•  Checking connected PlayStation 4 Camera")
        elif val < 90:
            self.lbl_task_driver.setText("✓  Windows WinUSB driver installed")
            self.lbl_task_firmware.setText("▸  Preparing camera firmware...")
            self.lbl_task_camera.setText("•  Checking connected PlayStation 4 Camera")
        elif val < 100:
            self.lbl_task_driver.setText("✓  Windows WinUSB driver installed")
            self.lbl_task_firmware.setText("✓  Camera firmware verified")
            self.lbl_task_camera.setText("▸  Checking connected PlayStation 4 Camera...")
        else:
            self.lbl_task_driver.setText("✓  Windows WinUSB driver installed")
            self.lbl_task_firmware.setText("✓  Camera firmware verified")
            self.lbl_task_camera.setText("✓  Setup complete")
        self._style_progress()

    def show_finish(self, ok: bool, detail_message: str) -> None:
        self._current_step = self.STEP_FINISH
        self._finish_ok = bool(ok)
        self.step_stack.setCurrentIndex(self.STEP_FINISH)
        self._refresh_finish_icon()

        if ok:
            self.lbl_finish_title.setText("You're all set!")
            self.lbl_finish_sub.setText(
                "Your PlayStation 4 Camera driver and firmware are ready for Preview and compatible games."
            )
            self.lbl_finish_detail.setText(
                detail_message
                or "Click Open Camera Preview below to test your PlayStation 4 Camera live right now."
            )
            self.btn_secondary.setText("Open Driver Manager")
            self.btn_secondary.setVisible(True)
            self.btn_secondary.setEnabled(True)
            self.btn_primary.setText("Open Camera Preview")
            self.btn_primary.setVisible(True)
            self.btn_primary.setEnabled(True)
        else:
            self.lbl_finish_title.setText("Installation Did Not Complete")
            self.lbl_finish_sub.setText(
                "Nothing was broken on your PC. You can try again or continue to the app."
            )
            self.lbl_finish_detail.setText(
                detail_message or "Administrator permission was cancelled or the driver installation failed."
            )
            self.btn_secondary.setText("Skip for now")
            self.btn_secondary.setVisible(True)
            self.btn_secondary.setEnabled(True)
            self.btn_primary.setText("Try Again")
            self.btn_primary.setVisible(True)
            self.btn_primary.setEnabled(True)

        self._refresh_step_badges()

    def _handle_primary_clicked(self) -> None:
        if self._current_step == self.STEP_WELCOME:
            if self._on_start_install is not None:
                self._on_start_install()
        elif self._current_step == self.STEP_FINISH:
            if self._finish_ok:
                if self._on_open_preview is not None:
                    self._on_open_preview()
            elif self._on_start_install is not None:
                self._on_start_install()

    def _handle_secondary_clicked(self) -> None:
        if self._current_step == self.STEP_FINISH and self._finish_ok:
            if self._on_open_driver is not None:
                self._on_open_driver()
        elif self._on_skip is not None:
            self._on_skip()

    # =========================================================================
    # STYLING & THEME
    # =========================================================================
    def _refresh_step_badges(self) -> None:
        for idx, (dot, lbl) in enumerate(self._step_badges):
            if idx < self._current_step or (self._current_step == self.STEP_FINISH and idx == 2 and self._finish_ok):
                dot.setText("✓")
                dot.setStyleSheet(
                    "background-color: #FFFFFF; color: #0052B4; font-weight: 700; "
                    f"font-family: '{self.font_heading}'; font-size: 12px; border-radius: 13px;"
                )
                lbl.setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 13px; font-weight: 600; "
                    "color: #FFFFFF; background: transparent;"
                )
            elif idx == self._current_step:
                dot.setText(str(idx + 1))
                dot.setStyleSheet(
                    "background-color: #FFFFFF; color: #0052B4; font-weight: 700; "
                    f"font-family: '{self.font_heading}'; font-size: 12px; border-radius: 13px;"
                )
                lbl.setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 13px; font-weight: 700; "
                    "color: #FFFFFF; background: transparent;"
                )
            else:
                dot.setText(str(idx + 1))
                dot.setStyleSheet(
                    "background-color: rgba(255, 255, 255, 0.18); color: rgba(255, 255, 255, 0.85); "
                    f"font-family: '{self.font_heading}'; font-size: 12px; font-weight: 600; border-radius: 13px;"
                )
                lbl.setStyleSheet(
                    f"font-family: '{self.font_heading}'; font-size: 13px; font-weight: 500; "
                    "color: rgba(255, 255, 255, 0.72); background: transparent;"
                )

    def _style_progress(self) -> None:
        pct = self.progress_bar.value()
        bar_col = PALETTE["status_ok"] if pct >= 100 else PALETTE["ps_blue"]
        self.progress_bar.setStyleSheet(
            f"QProgressBar {{ background-color: {PALETTE['border_subtle']}; border: none; border-radius: 4px; }}"
            f"QProgressBar::chunk {{ background-color: {bar_col}; border-radius: 4px; }}"
        )
        self.lbl_inst_pct.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 12px; font-weight: 700; "
            f"color: {bar_col}; background: transparent;"
        )

    def refresh_theme(self) -> None:
        grad_top = "#0D3B8E" if is_dark_mode() else "#0052B4"
        grad_bot = "#0A2356" if is_dark_mode() else "#003580"
        self.banner_panel.setStyleSheet(
            f"QFrame#wizardBanner {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, "
            f"stop:0 {grad_top}, stop:1 {grad_bot}); border: none; }}"
        )
        self.lbl_banner_title.setStyleSheet(
            f"font-family: '{self.font_title}'; font-size: 24px; font-weight: 600; color: #FFFFFF; background: transparent;"
        )
        self.lbl_banner_sub.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 12px; font-weight: 500; "
            "color: rgba(255, 255, 255, 0.85); background: transparent;"
        )
        self.lbl_banner_foot.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 10.5px; "
            "color: rgba(255, 255, 255, 0.72); background: transparent;"
        )

        title_css = (
            f"font-family: '{self.font_title}'; font-size: 24px; font-weight: 600; "
            f"color: {PALETTE['text_main']}; background: transparent;"
        )
        desc_css = (
            f"font-family: '{self.font_body}'; font-size: 12.5px; "
            f"color: {PALETTE['text_muted']}; background: transparent;"
        )
        for lbl in (self.lbl_welcome_title, self.lbl_inst_title, self.lbl_finish_title):
            lbl.setStyleSheet(title_css)
        for lbl in (self.lbl_welcome_desc, self.lbl_inst_desc, self.lbl_finish_sub):
            lbl.setStyleSheet(desc_css)

        self.lbl_what_hdr.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 12.5px; font-weight: 700; "
            f"color: {PALETTE['text_main']}; background: transparent;"
        )
        bullet_css = (
            f"font-family: '{self.font_body}'; font-size: 12px; "
            f"color: {PALETTE['text_main']}; background: transparent;"
        )
        for lbl in self._welcome_bullets:
            lbl.setStyleSheet(bullet_css)
        for lbl in (self.lbl_task_driver, self.lbl_task_firmware, self.lbl_task_camera, self.lbl_finish_detail):
            lbl.setStyleSheet(bullet_css)

        self.lbl_inst_step.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 12px; font-weight: 600; "
            f"color: {PALETTE['text_main']}; background: transparent;"
        )
        self.hw_hint_box.setStyleSheet(
            f"QFrame#wizardHwHint {{ background-color: {PALETTE['bg_card_subtle']}; "
            f"border: 1px solid {PALETTE['border_subtle']}; border-radius: 12px; }}"
        )
        self.lbl_hint_text.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11.5px; "
            f"color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        self.lbl_uac_note.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; "
            f"color: {PALETTE['text_dim']}; background: transparent;"
        )
        self.footer_sep.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; max-height: 1px; border: none;")
        self._style_progress()
        self._refresh_step_badges()


__all__ = ["FirstStartWizardPage"]
