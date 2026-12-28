"""
Full-Window Settings View for LPSCam Camera Viewer (Qt 6).
Lives at index 1 of the main window's root stack, so it covers the whole window (sidebar
included), like the Settings page of Legacy PSCam Sensor. Top tab navigation:
  - General: read-only PlayStation 4 Camera driver status (camera state, driver package,
             cached firmware) with a Refresh button.
  - About:   app name, version and a short description.
The bottom-left "<" button (or Esc) goes back. Driver install, repair and removal are handled
only by LPSCam SDK Setup (the installer), never from the app.
"""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ui.driver_status import describe_driver_status
from ui.theme import PALETTE
from ui.widgets import CardSectionHeader, SettingRow, SlidingStackedWidget, StatusPill
from version import VERSION_STRING

VIEWER_NAME = "LPSCam Camera Viewer"


class SettingsPage(QWidget):
    """Full-window 2-tab Settings page (General, About) embedded in the main window's root stack."""

    TAB_ORDER = ("general", "about")

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        font_title: str = "Segoe UI",
        font_heading: str = "Segoe UI",
        font_body: str = "Segoe UI",
        on_back: Optional[Callable[[], None]] = None,
        on_refresh: Optional[Callable[[], None]] = None,
    ):
        super().__init__(parent)
        self.setObjectName("settingsPage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        # Programmatic focus on open so Esc reaches keyPressEvent
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.font_title = font_title
        self.font_heading = font_heading
        self.font_body = font_body
        self._on_back = on_back
        self._on_refresh = on_refresh
        self.active_tab: str = "general"

        self._hw_status: dict = {"state": "DISCONNECTED"}
        self._drv_info: dict = {}
        self._pix_status = {"ok": QPixmap(), "warn": QPixmap(), "err": QPixmap()}
        self._pix_gear_act = QPixmap()
        self._pix_gear_inact = QPixmap()
        self._pix_info_act = QPixmap()
        self._pix_info_inact = QPixmap()
        self._theme_widgets: list = []
        self._hero_labels: list = []

        self._build_ui()
        self.refresh_theme()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(28, 20, 28, 18)
        outer.setSpacing(12)

        top_nav = QHBoxLayout()
        top_nav.setContentsMargins(0, 0, 0, 2)
        top_nav.setSpacing(10)

        self.btn_tab_general = QPushButton("  General", self)
        self.btn_tab_general.setFixedSize(126, 42)
        self.btn_tab_general.setIconSize(QSize(18, 18))
        self.btn_tab_general.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tab_general.clicked.connect(lambda: self.switch_tab("general"))

        self.btn_tab_about = QPushButton("  About", self)
        self.btn_tab_about.setFixedSize(116, 42)
        self.btn_tab_about.setIconSize(QSize(18, 18))
        self.btn_tab_about.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_tab_about.clicked.connect(lambda: self.switch_tab("about"))

        top_nav.addStretch()
        top_nav.addWidget(self.btn_tab_general)
        top_nav.addWidget(self.btn_tab_about)
        top_nav.addStretch()
        outer.addLayout(top_nav)

        self.top_sep = QFrame(self)
        self.top_sep.setFrameShape(QFrame.Shape.HLine)
        outer.addWidget(self.top_sep)

        self.tab_stack = SlidingStackedWidget(self)
        outer.addWidget(self.tab_stack, 1)

        self.general_tab = self._build_general_tab()
        self.tab_stack.addWidget(self.general_tab)
        self.about_tab = self._build_about_tab()
        self.tab_stack.addWidget(self.about_tab)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 4, 0, 0)
        self.btn_back = QPushButton("<", self)
        self.btn_back.setProperty("class", "btn_secondary")
        self.btn_back.setFixedSize(38, 38)
        self.btn_back.setToolTip("Back")
        self.btn_back.setAccessibleName("Back")
        self.btn_back.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_back.clicked.connect(self._handle_back)
        footer.addWidget(self.btn_back, 0, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)
        footer.addStretch()
        outer.addLayout(footer)

    def _build_scroll_column(self, object_name: str):
        """Returns `(container, column_widget, column_layout)`: a centered, max-740px scrollable column."""
        container = QWidget(self.tab_stack)
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 4, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea(container)
        scroll.setObjectName(object_name)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        # Scoped to the viewport: an unscoped sheet cascades and strips borders from every child
        scroll.viewport().setStyleSheet("QWidget#qt_scrollarea_viewport { background: transparent; border: none; }")

        host = QWidget()
        host.setObjectName("settingsScrollHost")
        host.setStyleSheet("QWidget#settingsScrollHost { background: transparent; }")
        host_lay = QHBoxLayout(host)
        host_lay.setContentsMargins(0, 0, 0, 0)
        host_lay.addStretch(1)

        col_widget = QWidget(host)
        col_widget.setMaximumWidth(740)
        col_widget.setObjectName("settingsScrollColumn")
        col_widget.setStyleSheet("QWidget#settingsScrollColumn { background: transparent; }")
        col = QVBoxLayout(col_widget)
        col.setContentsMargins(4, 4, 8, 8)
        col.setSpacing(14)

        host_lay.addWidget(col_widget, 100)
        host_lay.addStretch(1)
        scroll.setWidget(host)
        outer.addWidget(scroll)
        return container, col_widget, col

    def _add_hero(self, col: QVBoxLayout, parent: QWidget, title: str, subtitle: str):
        box = QVBoxLayout()
        box.setSpacing(2)
        lbl_title = QLabel(title, parent)
        lbl_sub = QLabel(subtitle, parent)
        lbl_sub.setWordWrap(True)
        box.addWidget(lbl_title)
        box.addWidget(lbl_sub)
        col.addLayout(box)
        self._hero_labels.append((lbl_title, lbl_sub))
        return lbl_title, lbl_sub

    def _build_general_tab(self) -> QWidget:
        container, col_widget, col = self._build_scroll_column("settingsGeneralScroll")
        self.lbl_general_title, self.lbl_general_sub = self._add_hero(
            col, col_widget, "General", "PlayStation 4 Camera connection, driver package and camera firmware."
        )

        self.driver_card = QFrame(col_widget)
        self.driver_card.setProperty("class", "card")
        card_lay = QVBoxLayout(self.driver_card)
        card_lay.setContentsMargins(0, 0, 0, 12)
        card_lay.setSpacing(8)

        self.driver_header = CardSectionHeader(
            "PlayStation 4 Camera",
            "Read-only driver and firmware status",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.driver_card,
        )
        self.btn_refresh = QPushButton(" Refresh", self.driver_header)
        self.btn_refresh.setProperty("class", "btn_secondary")
        self.btn_refresh.setFixedHeight(30)
        self.btn_refresh.setIconSize(QSize(14, 14))
        self.btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_refresh.clicked.connect(self._handle_refresh)
        self.driver_header.right_layout.addWidget(self.btn_refresh)
        self._theme_widgets.append(self.driver_header)
        card_lay.addWidget(self.driver_header)

        body = QVBoxLayout()
        body.setContentsMargins(16, 6, 16, 2)
        body.setSpacing(10)

        st_top = QHBoxLayout()
        st_top.setSpacing(12)
        self.lbl_status_icon = QLabel(self.driver_card)
        self.lbl_status_icon.setFixedSize(38, 38)
        st_top.addWidget(self.lbl_status_icon, alignment=Qt.AlignmentFlag.AlignTop)

        st_text = QVBoxLayout()
        st_text.setSpacing(2)
        self.lbl_hw_title = QLabel("Checking PlayStation 4 Camera...", self.driver_card)
        self.lbl_hw_subtitle = QLabel("Looking for your camera and driver status...", self.driver_card)
        self.lbl_hw_subtitle.setWordWrap(True)
        st_text.addWidget(self.lbl_hw_title)
        st_text.addWidget(self.lbl_hw_subtitle)
        st_top.addLayout(st_text, stretch=1)
        body.addLayout(st_top)

        pills_row = QHBoxLayout()
        pills_row.setSpacing(8)
        self.pill_driver = StatusPill("Driver: Checking", "neutral", self.font_heading, self.driver_card)
        self.pill_hardware = StatusPill("Camera: Checking", "neutral", self.font_heading, self.driver_card)
        self._theme_widgets.extend([self.pill_driver, self.pill_hardware])
        pills_row.addWidget(self.pill_driver)
        pills_row.addWidget(self.pill_hardware)
        pills_row.addStretch()
        body.addLayout(pills_row)
        card_lay.addLayout(body)

        self.row_driver = SettingRow(
            "Driver Package",
            "Checking Windows driver status...",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=True,
            parent=self.driver_card,
        )
        self.row_firmware = SettingRow(
            "Camera Firmware",
            "Checking...",
            font_heading=self.font_heading,
            font_body=self.font_body,
            show_divider=False,
            parent=self.driver_card,
        )
        self._theme_widgets.extend([self.row_driver, self.row_firmware])
        card_lay.addWidget(self.row_driver)
        card_lay.addWidget(self.row_firmware)

        self.lbl_footnote = QLabel(
            "Driver install and repair are handled by LPSCam SDK Setup. To repair the driver, run "
            "LPSCam SDK Setup again.",
            self.driver_card,
        )
        self.lbl_footnote.setWordWrap(True)
        self.lbl_footnote.setContentsMargins(16, 0, 16, 0)
        card_lay.addWidget(self.lbl_footnote)

        col.addWidget(self.driver_card)
        col.addStretch()
        return container

    def _build_about_tab(self) -> QWidget:
        container, col_widget, col = self._build_scroll_column("settingsAboutScroll")
        self.lbl_about_title, self.lbl_about_sub = self._add_hero(
            col, col_widget, "About", "Application information."
        )

        self.about_card = QFrame(col_widget)
        self.about_card.setProperty("class", "card")
        card_lay = QVBoxLayout(self.about_card)
        card_lay.setContentsMargins(0, 0, 0, 4)
        card_lay.setSpacing(0)

        self.about_header = CardSectionHeader(
            VIEWER_NAME,
            f"LPSCam SDK {VERSION_STRING}",
            font_heading=self.font_heading,
            font_body=self.font_body,
            parent=self.about_card,
        )
        self._theme_widgets.append(self.about_header)
        card_lay.addWidget(self.about_header)

        rows = (
            ("Version", VERSION_STRING),
            (
                "Description",
                "Live preview and body tracking viewer for the PlayStation 4 Camera, built on LPSCam.dll "
                "and LPSCamService.",
            ),
            ("Components", "Camera Preview (instant live video) and Body Tracking (skeleton & silhouette)."),
            ("Driver & Firmware", "Installed by LPSCam SDK Setup. The Viewer only shows their status."),
        )
        self.about_rows = []
        for i, (title, subtitle) in enumerate(rows):
            row = SettingRow(
                title,
                subtitle,
                font_heading=self.font_heading,
                font_body=self.font_body,
                show_divider=i < len(rows) - 1,
                parent=self.about_card,
            )
            self.about_rows.append(row)
            self._theme_widgets.append(row)
            card_lay.addWidget(row)

        col.addWidget(self.about_card)
        col.addStretch()
        return container

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def switch_tab(self, tab_id: str, animate: bool = True) -> None:
        if tab_id not in self.TAB_ORDER:
            tab_id = "general"
        self.active_tab = tab_id
        idx = self.TAB_ORDER.index(tab_id)
        if animate:
            self.tab_stack.slide_to_index(idx)
        else:
            self.tab_stack.stop_animation()
            self.tab_stack.setCurrentIndex(idx)
        self._apply_tab_styles()

    def set_icons(
        self,
        *,
        pix_ok: QPixmap,
        pix_warn: QPixmap,
        pix_err: QPixmap,
        icon_reload: QIcon,
        pix_gear_act: Optional[QPixmap] = None,
        pix_gear_inact: Optional[QPixmap] = None,
        pix_info_act: Optional[QPixmap] = None,
        pix_info_inact: Optional[QPixmap] = None,
    ) -> None:
        self._pix_status = {"ok": pix_ok, "warn": pix_warn, "err": pix_err}
        self.btn_refresh.setIcon(icon_reload)
        self._pix_gear_act = pix_gear_act or QPixmap()
        self._pix_gear_inact = pix_gear_inact or QPixmap()
        self._pix_info_act = pix_info_act or QPixmap()
        self._pix_info_inact = pix_info_inact or QPixmap()
        self._apply_tab_styles()
        self._apply_status_visuals()

    def update_status(self, hw_status: dict, drv_info: dict) -> None:
        self._hw_status = dict(hw_status or {})
        self._drv_info = dict(drv_info or {})
        self._apply_status_visuals()

    def stop_animation(self) -> None:
        self.tab_stack.stop_animation()

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key.Key_Escape:
            event.accept()
            self._handle_back()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Theme
    # ------------------------------------------------------------------
    def _apply_tab_styles(self) -> None:
        act_css = f"""
            QPushButton {{
                background-color: {PALETTE["tab_gray_act"]};
                color: {PALETTE["text_main"]};
                font-family: '{self.font_heading}', sans-serif;
                font-size: 12px;
                font-weight: 600;
                border: 1px solid {PALETTE["tab_gray_border"]};
                border-radius: 10px;
            }}
        """
        inact_css = f"""
            QPushButton {{
                background-color: transparent;
                color: {PALETTE["text_muted"]};
                font-family: '{self.font_heading}', sans-serif;
                font-size: 12px;
                font-weight: 600;
                border: 1px solid transparent;
                border-radius: 10px;
            }}
            QPushButton:hover {{
                background-color: {PALETTE["tab_gray_hover"]};
                color: {PALETTE["text_main"]};
            }}
        """
        specs = (
            ("general", self.btn_tab_general, self._pix_gear_act, self._pix_gear_inact),
            ("about", self.btn_tab_about, self._pix_info_act, self._pix_info_inact),
        )
        for tid, btn, p_act, p_inact in specs:
            is_act = self.active_tab == tid
            btn.setStyleSheet(act_css if is_act else inact_css)
            pix = p_act if is_act else p_inact
            if not pix.isNull():
                btn.setIcon(QIcon(pix))

    def refresh_theme(self) -> None:
        self.setStyleSheet(
            f"QWidget#settingsPage {{ background-color: {PALETTE['bg_window']}; color: {PALETTE['text_main']}; "
            f"font-family: '{self.font_body}'; }}"
            "QScrollArea#settingsGeneralScroll, QScrollArea#settingsAboutScroll { background: transparent; border: none; }"
        )
        self.top_sep.setStyleSheet(f"background-color: {PALETTE['border_subtle']}; max-height: 1px; border: none;")
        self._apply_tab_styles()
        for lbl_title, lbl_sub in self._hero_labels:
            lbl_title.setStyleSheet(
                f"font-family: '{self.font_title}'; font-size: 24px; font-weight: 600; "
                f"color: {PALETTE['ps_blue']}; background: transparent; border: none;"
            )
            lbl_sub.setStyleSheet(
                f"font-family: '{self.font_body}'; font-size: 13px; "
                f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
            )
        self.lbl_status_icon.setStyleSheet("background: transparent; border: none;")
        self.lbl_hw_title.setStyleSheet(
            f"font-family: '{self.font_heading}'; font-size: 13px; font-weight: bold; "
            f"color: {PALETTE['text_main']}; background: transparent; border: none;"
        )
        self.lbl_hw_subtitle.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 11px; "
            f"color: {PALETTE['text_muted']}; background: transparent; border: none;"
        )
        self.lbl_footnote.setStyleSheet(
            f"font-family: '{self.font_body}'; font-size: 10.5px; "
            f"color: {PALETTE['text_dim']}; background: transparent; border: none;"
        )
        for w in self._theme_widgets:
            w.refresh_theme()
        self.btn_back.setStyleSheet(
            f"QPushButton {{ background-color: {PALETTE['bg_sidebar_btn']}; padding: 0px 0px 2px 0px; "
            "font-size: 16px; font-weight: 700; }"
            f"QPushButton:hover {{ background-color: {PALETTE['bg_sidebar_btn_hover']}; }}"
        )
        self._apply_status_visuals()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _handle_back(self) -> None:
        if self._on_back is not None:
            self._on_back()

    def _handle_refresh(self) -> None:
        if self._on_refresh is not None:
            self._on_refresh()

    def _apply_status_visuals(self) -> None:
        desc = describe_driver_status(self._hw_status, self._drv_info)
        self.lbl_status_icon.setPixmap(self._pix_status.get(desc["icon"], QPixmap()))
        self.lbl_hw_title.setText(desc["title"])
        self.lbl_hw_subtitle.setText(desc["subtitle"])
        self.pill_hardware.set_tone(*desc["hw_pill"])
        self.pill_driver.set_tone(*desc["drv_pill"])
        if self.row_driver.lbl_subtitle is not None:
            self.row_driver.lbl_subtitle.setText(desc["detail"])
        if self.row_firmware.lbl_subtitle is not None:
            self.row_firmware.lbl_subtitle.setText(desc["firmware"])


__all__ = ["SettingsPage", "VIEWER_NAME"]
